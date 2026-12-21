"""
AWS Open Data source for Copernicus DEM.

Provides free access to Copernicus GLO-30 and GLO-90 DEM without API key.
Data is hosted on AWS S3 as Cloud-Optimized GeoTIFFs (COGs).

Registry: https://registry.opendata.aws/copernicus-dem/
"""

import io
import threading
import os
import math
from pathlib import Path
from typing import Optional, Tuple
from urllib.request import urlopen, Request
from urllib.error import HTTPError, URLError

import numpy as np

try:
    import rasterio
    from rasterio.windows import from_bounds
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

from .base import DataSource, DataSourceResult
from ..config import get_config


class AWSCopernicusSource(DataSource):
    """
    Copernicus DEM from AWS Open Data.
    
    No API key required. Data is organized in 1°x1° tiles.
    
    Available resolutions:
    - COP30 (GLO-30): 30m resolution
    - COP90 (GLO-90): 90m resolution
    
    S3 bucket: s3://copernicus-dem-30m/ and s3://copernicus-dem-90m/
    HTTP access: https://copernicus-dem-30m.s3.amazonaws.com/
    """
    
    name = "AWS Copernicus DEM"
    regions = []  # Global
    
    # Base URLs for COG tiles (HTTP, no auth needed)
    BASE_URLS = {
        "COP30": "https://copernicus-dem-30m.s3.amazonaws.com",
        "COP90": "https://copernicus-dem-90m.s3.amazonaws.com",
    }
    
    def __init__(self, dem_type: str = "COP30"):
        """
        Initialize AWS Copernicus source.
        
        Args:
            dem_type: "COP30" (30m) or "COP90" (90m)
        """
        if dem_type not in self.BASE_URLS:
            raise ValueError(f"Unknown DEM type: {dem_type}. Available: {list(self.BASE_URLS.keys())}")
        
        self.dem_type = dem_type
        self.resolution = 30.0 if dem_type == "COP30" else 90.0
        self._cache_dir: Optional[Path] = None
    
    def _get_cache_dir(self) -> Path:
        """Get cache directory for downloaded tiles."""
        if self._cache_dir:
            return self._cache_dir
        
        config = get_config()
        cache_path = config.get("paths", {}).get("downloads", "./downloads")
        self._cache_dir = Path(cache_path) / "aws_copernicus"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        return self._cache_dir
    
    def _get_tile_name(self, lat: int, lon: int) -> str:
        """
        Get the tile filename for a 1°x1° cell.
        
        Copernicus DEM naming convention:
        - Copernicus_DSM_COG_10_N46_00_E007_00_DEM.tif
        - Format: Copernicus_DSM_COG_{resolution}_{NS}{lat}_{EW}{lon}_DEM.tif
        """
        res_code = "10" if self.dem_type == "COP30" else "30"
        
        ns = "N" if lat >= 0 else "S"
        ew = "E" if lon >= 0 else "W"
        
        lat_abs = abs(lat)
        lon_abs = abs(lon)
        
        return f"Copernicus_DSM_COG_{res_code}_{ns}{lat_abs:02d}_00_{ew}{lon_abs:03d}_00_DEM"
    
    def _get_tile_url(self, lat: int, lon: int) -> str:
        """Get the URL for a 1°x1° tile."""
        tile_name = self._get_tile_name(lat, lon)
        base_url = self.BASE_URLS[self.dem_type]
        return f"{base_url}/{tile_name}/{tile_name}.tif"
    
    def _get_tiles_for_bbox(
        self, 
        south: float, 
        north: float, 
        west: float, 
        east: float
    ) -> list:
        """Get list of tile coordinates needed to cover a bounding box."""
        # Get integer tile coordinates (floor for south/west, ceil for north/east)
        min_lat = int(math.floor(south))
        max_lat = int(math.floor(north))
        min_lon = int(math.floor(west))
        max_lon = int(math.floor(east))
        
        tiles = []
        for lat in range(min_lat, max_lat + 1):
            for lon in range(min_lon, max_lon + 1):
                tiles.append((lat, lon))
        
        return tiles
    
    def _download_tile(self, lat: int, lon: int) -> Optional[Path]:
        """Download a single tile, using cache if available."""
        cache_dir = self._get_cache_dir()
        tile_name = self._get_tile_name(lat, lon)
        cache_path = cache_dir / f"{tile_name}.tif"
        
        if cache_path.exists():
            return cache_path
        
        url = self._get_tile_url(lat, lon)
        
        try:
            try:
                import requests
            except ImportError:
                requests = None
            if requests is not None:
                # requests copes better with proxies / large bodies than urllib
                resp = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=120)
                if resp.status_code in (403, 404):
                    return None  # tile does not exist (ocean, etc.)
                resp.raise_for_status()
                data = resp.content
                expected = resp.headers.get('Content-Length')
                if expected is not None and len(data) != int(expected):
                    raise IOError(f"truncated download of {url}: {len(data)}/{expected} bytes")
            else:
                request = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                with urlopen(request, timeout=60) as response:
                    data = response.read()

            # Write atomically so an interrupted run never leaves a corrupt cache file
            tmp_path = cache_path.with_suffix(f'.{os.getpid()}.{threading.get_ident()}.part')  # unique per worker
            with open(tmp_path, 'wb') as f:
                f.write(data)
            tmp_path.replace(cache_path)

            return cache_path
            
        except (HTTPError, URLError) as e:
            # Tile might not exist (ocean, etc.)
            return None
    
    def is_available(self, lat: float, lon: float, radius_m: float) -> bool:
        """Check if data is available (always True for land areas)."""
        return HAS_RASTERIO
    
    def fetch(
        self,
        lat: float,
        lon: float,
        radius_m: float,
        **kwargs
    ) -> DataSourceResult:
        """
        Fetch DEM data from AWS Copernicus.
        
        Args:
            lat: Center latitude
            lon: Center longitude  
            radius_m: Radius in meters
        """
        if not HAS_RASTERIO:
            raise RuntimeError("rasterio is required for AWS Copernicus source")
        
        # Calculate bounding box
        lat_offset = radius_m / 111320
        lon_offset = radius_m / (111320 * math.cos(math.radians(lat)))
        
        south = lat - lat_offset
        north = lat + lat_offset
        west = lon - lon_offset
        east = lon + lon_offset
        
        print(f"📍 Fetching {self.dem_type} from AWS for bbox: {south:.4f},{west:.4f} to {north:.4f},{east:.4f}")
        
        # Get required tiles
        tiles = self._get_tiles_for_bbox(south, north, west, east)
        print(f"   Tiles needed: {len(tiles)}")
        
        # Download tiles
        tile_paths = []
        for tile_lat, tile_lon in tiles:
            path = self._download_tile(tile_lat, tile_lon)
            if path:
                tile_paths.append(path)
        
        if not tile_paths:
            raise RuntimeError(f"No tiles found for location ({lat}, {lon})")
        
        # If single tile, just read the portion we need
        if len(tile_paths) == 1:
            height_map, pixel_size = self._read_tile_region(
                tile_paths[0], south, north, west, east
            )
        else:
            # Multiple tiles: merge them
            height_map, pixel_size = self._merge_tiles(
                tile_paths, south, north, west, east
            )
        
        # Flip to match expected orientation
        height_map = np.flip(height_map, axis=0)
        
        actual_resolution = (pixel_size[0] + pixel_size[1]) / 2
        
        return DataSourceResult(
            north_up=False,
            height_map=height_map,
            resolution=actual_resolution,
            source=f"{self.name} ({self.dem_type})",
            crs="EPSG:4326",
            pixel_size=pixel_size,
            source_files=[str(p) for p in tile_paths],
            messages=[
                f"Downloaded from AWS Open Data",
                f"Tiles used: {len(tile_paths)}",
                f"Resolution: {actual_resolution:.2f}m/px"
            ]
        )
    
    def _read_tile_region(
        self, 
        tile_path: Path, 
        south: float, 
        north: float, 
        west: float, 
        east: float
    ) -> Tuple[np.ndarray, Tuple[float, float]]:
        """Read a region from a single tile."""
        with rasterio.open(tile_path) as src:
            # Get window for our bounding box
            window = from_bounds(west, south, east, north, src.transform)
            
            # Read the data
            data = src.read(1, window=window)
            
            # Convert to float and handle nodata
            # Copernicus DEM uses 0 as nodata
            result = data.astype(np.float32)
            src_nodata = src.nodata if src.nodata is not None else 0
            result[result == src_nodata] = np.nan
            
            # Calculate pixel size in meters
            transform = src.transform
            pixel_width_deg = abs(transform[0])
            pixel_height_deg = abs(transform[4])
            
            center_lat = (south + north) / 2
            pixel_width_m = pixel_width_deg * 111320 * math.cos(math.radians(center_lat))
            pixel_height_m = pixel_height_deg * 111320
            
            return result, (pixel_width_m, pixel_height_m)
    
    def _merge_tiles(
        self,
        tile_paths: list,
        south: float,
        north: float,
        west: float,
        east: float
    ) -> Tuple[np.ndarray, Tuple[float, float]]:
        """Merge multiple tiles into a single array."""
        from rasterio.merge import merge
        from rasterio.io import MemoryFile
        
        # Open all tiles
        datasets = [rasterio.open(p) for p in tile_paths]
        
        try:
            # Get nodata value from first dataset (Copernicus uses 0 for nodata!)
            # We need to explicitly set nodata=0 and replace with NaN after
            src_nodata = datasets[0].nodata
            if src_nodata is None:
                # Copernicus DEM uses 0 as nodata but may not have it set in metadata
                src_nodata = 0
            
            # Merge tiles with explicit nodata handling
            mosaic, out_transform = merge(
                datasets, 
                bounds=(west, south, east, north),
                nodata=src_nodata
            )
            
            # Convert nodata (0) to NaN for proper handling downstream
            result = mosaic[0].astype(np.float32)
            result[result == src_nodata] = np.nan
            
            # Get pixel size
            pixel_width_deg = abs(out_transform[0])
            pixel_height_deg = abs(out_transform[4])
            
            center_lat = (south + north) / 2
            pixel_width_m = pixel_width_deg * 111320 * math.cos(math.radians(center_lat))
            pixel_height_m = pixel_height_deg * 111320
            
            return result, (pixel_width_m, pixel_height_m)
            
        finally:
            for ds in datasets:
                ds.close()
    
    def get_expected_resolution(self, lat: float, lon: float) -> float:
        """Get the expected resolution."""
        return self.resolution

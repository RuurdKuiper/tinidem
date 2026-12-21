"""
JAXA ALOS World 3D 30m (AW3D30) direct download helper.

Uses JAXA's public HTTPS data distribution for AW3D30 DEM tiles.
No API key or authentication required.

Note: JAXA may require registration for bulk downloads, but individual 
tile downloads typically work without authentication.
"""

import zipfile
from io import BytesIO
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import rasterio
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# JAXA distribution server base URL
JAXA_BASE_URL = "https://www.eorc.jaxa.jp/ALOS/aw3d30/data/release_v2303"

# Cache directory
_CACHE_DIR: Optional[Path] = None


def _get_cache_dir() -> Path:
    """Get or create cache directory."""
    global _CACHE_DIR
    if _CACHE_DIR is None:
        from ..config import cache_dir
        _CACHE_DIR = cache_dir() / "jaxa_aw3d30"
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return _CACHE_DIR


def _get_tile_name(lat: float, lon: float) -> str:
    """
    Get the AW3D30 tile name for a lat/lon coordinate.
    
    AW3D30 uses 1x1 degree tiles named by their SW corner.
    E.g., N045E010 covers lat 45-46, lon 10-11.
         N045W107 covers lat 45-46, lon -107 to -106.
    
    Must use floor() not int() because int() truncates toward zero,
    which gives wrong tiles for negative coordinates.
    """
    import math
    
    # Get the tile's SW corner using floor (tiles are named by SW corner)
    lat_floor = math.floor(lat)
    lon_floor = math.floor(lon)
    
    # Determine N/S prefix and value
    if lat_floor >= 0:
        lat_prefix = "N"
        lat_val = lat_floor
    else:
        lat_prefix = "S"
        lat_val = abs(lat_floor)
    
    # Determine E/W prefix and value
    if lon_floor >= 0:
        lon_prefix = "E"
        lon_val = lon_floor
    else:
        lon_prefix = "W"
        lon_val = abs(lon_floor)
    
    return f"{lat_prefix}{lat_val:03d}{lon_prefix}{lon_val:03d}"


def _get_5deg_folder(lat: float, lon: float) -> str:
    """
    Get the 5x5 degree folder name for a coordinate.
    """
    lat_base = (int(lat) // 5) * 5
    lon_base = (int(lon) // 5) * 5
    
    if lat >= 0:
        lat_prefix = "N"
    else:
        lat_prefix = "S"
        lat_base = abs(lat_base)
    
    if lon >= 0:
        lon_prefix = "E"
    else:
        lon_prefix = "W"
        lon_base = abs(lon_base)
    
    return f"{lat_prefix}{lat_base:03d}{lon_prefix}{lon_base:03d}"


def _create_session() -> requests.Session:
    """Create session with retry logic."""
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (compatible; terrain-tool)"
    })
    return session


def _download_tile(tile_name: str, session: requests.Session) -> Optional[Path]:
    """
    Download a single AW3D30 tile.
    
    Args:
        tile_name: Tile name like "N045E010"
        session: Requests session
        
    Returns:
        Path to the downloaded DSM file, or None if not available
    """
    cache_dir = _get_cache_dir()
    cached_tif = cache_dir / f"{tile_name}_AVE_DSM.tif"
    
    if cached_tif.exists():
        return cached_tif
    
    # Parse tile name to get coordinates
    lat_sign = 1 if tile_name[0] == 'N' else -1
    lat = lat_sign * int(tile_name[1:4])
    lon_sign = 1 if tile_name[4] == 'E' else -1
    lon = lon_sign * int(tile_name[5:8])
    
    folder_5deg = _get_5deg_folder(lat, lon)
    
    # Try multiple URL patterns
    url_patterns = [
        f"{JAXA_BASE_URL}/{folder_5deg}/{tile_name}.zip",
        f"https://www.eorc.jaxa.jp/ALOS/aw3d30/data/release_v2012/{folder_5deg}/{tile_name}.zip",
        f"https://www.eorc.jaxa.jp/ALOS/aw3d30/data/release_v1903/{folder_5deg}/{tile_name}.zip",
    ]
    
    for url in url_patterns:
        try:
            print(f"   Trying JAXA: {url}")
            response = session.get(url, timeout=60)
            
            if response.status_code == 200 and not response.content.startswith(b"PK"):
                # Since ~2025 JAXA answers every data URL with an HTML page:
                # downloads need a registered (free) JAXA account, which this
                # client does not implement. Planetary Computer serves AW3D30.
                print("   ⚠️ JAXA returned HTML instead of a zip (login required); "
                      "skipping direct download")
                return None

            if response.status_code == 200:
                # Extract the DSM file from zip
                with zipfile.ZipFile(BytesIO(response.content)) as zf:
                    # Find the DSM file (various naming conventions)
                    # New format: ALPSMLC30_N046E007_DSM.tif
                    # Old format: N046E007_AVE_DSM.tif
                    dsm_files = [f for f in zf.namelist() if "_DSM" in f and f.endswith(".tif")]
                    
                    if not dsm_files:
                        # Try to find any tif file
                        dsm_files = [f for f in zf.namelist() if f.endswith(".tif")]
                    
                    if dsm_files:
                        # Prefer DSM file over mask/stack files
                        dsm_name = next((f for f in dsm_files if "_DSM" in f), dsm_files[0])
                        
                        # Extract to temp location then move
                        zf.extract(dsm_name, cache_dir)
                        extracted = cache_dir / dsm_name
                        
                        # Rename to standard name
                        if extracted != cached_tif:
                            if extracted.parent != cache_dir:
                                # File is in a subfolder, move it out
                                extracted.rename(cached_tif)
                                # Try to remove empty subfolder
                                try:
                                    extracted.parent.rmdir()
                                except:
                                    pass
                            else:
                                extracted.rename(cached_tif)
                        
                        print(f"   ✅ Downloaded AW3D30 tile: {tile_name}")
                        return cached_tif
                        
        except Exception as e:
            print(f"   ⚠️ JAXA download failed ({url}): {e}")
            continue
    
    return None


def fetch_aw3d30(
    bounds: Tuple[float, float, float, float],
    target_shape: Optional[Tuple[int, int]] = None,
) -> Optional[np.ndarray]:
    """
    Fetch JAXA AW3D30 DEM for the given bounds.
    
    Args:
        bounds: (south, west, north, east) in degrees
        target_shape: Optional (height, width) to resample to
        
    Returns:
        Elevation array in meters, or None if not available
    """
    south, west, north, east = bounds
    
    # Check coverage (AW3D30 is roughly -60 to 60 latitude)
    if south > 60 or north < -60:
        print("   ⚠️ AW3D30: Region outside coverage")
        return None
    
    # Find all tiles needed (use floor for correct handling of negative coords)
    import math
    tiles_needed = set()
    for lat in range(math.floor(south), math.floor(north) + 1):
        for lon in range(math.floor(west), math.floor(east) + 1):
            tile_name = _get_tile_name(lat + 0.5, lon + 0.5)
            tiles_needed.add(tile_name)
    
    print(f"   AW3D30: Need {len(tiles_needed)} tiles")
    
    # Download tiles
    session = _create_session()
    downloaded_files = []
    for tile_name in sorted(tiles_needed):
        tile_path = _download_tile(tile_name, session)
        if tile_path:
            downloaded_files.append(tile_path)
    
    if not downloaded_files:
        print("   ⚠️ AW3D30: No tiles available")
        return None
    
    # Merge and clip tiles
    try:
        from rasterio.merge import merge
        from rasterio.windows import from_bounds, Window
        from scipy.ndimage import zoom
        
        if len(downloaded_files) == 1:
            # Single tile - read with bounds-aware clipping
            with rasterio.open(downloaded_files[0]) as src:
                # Get tile bounds
                tile_bounds = src.bounds  # (left, bottom, right, top) = (west, south, east, north)
                
                # Clamp requested bounds to tile coverage
                clamp_west = max(west, tile_bounds.left)
                clamp_east = min(east, tile_bounds.right)
                clamp_south = max(south, tile_bounds.bottom)
                clamp_north = min(north, tile_bounds.top)
                
                # Check if there's any overlap
                if clamp_west >= clamp_east or clamp_south >= clamp_north:
                    print(f"   ⚠️ AW3D30: No overlap with tile bounds")
                    return None
                
                # Calculate what portion we can read
                window = from_bounds(clamp_west, clamp_south, clamp_east, clamp_north, src.transform)
                
                # Ensure window is within raster bounds
                raster_window = Window(col_off=0, row_off=0, width=src.width, height=src.height)
                window = window.intersection(raster_window)
                
                if window.width <= 0 or window.height <= 0:
                    print(f"   ⚠️ AW3D30: No valid data within tile")
                    return None
                
                tile_data = src.read(1, window=window)
                
                # If we have partial coverage, create full output and place data
                if (clamp_west > west or clamp_east < east or 
                    clamp_south > south or clamp_north < north):
                    # Calculate full output size based on tile resolution
                    res_x = abs(src.transform.a)  # pixel width in degrees
                    res_y = abs(src.transform.e)  # pixel height in degrees
                    
                    full_height = int(round((north - south) / res_y))
                    full_width = int(round((east - west) / res_x))
                    
                    # Create NaN-filled output
                    data = np.full((full_height, full_width), np.nan, dtype=np.float32)
                    
                    # Calculate where to place the tile data
                    row_offset = int(round((north - clamp_north) / res_y))
                    col_offset = int(round((clamp_west - west) / res_x))
                    
                    # Place tile data (handle edge cases)
                    row_end = min(row_offset + tile_data.shape[0], full_height)
                    col_end = min(col_offset + tile_data.shape[1], full_width)
                    tile_h = row_end - row_offset
                    tile_w = col_end - col_offset
                    
                    if tile_h > 0 and tile_w > 0:
                        data[row_offset:row_end, col_offset:col_end] = tile_data[:tile_h, :tile_w]
                    
                    coverage = (tile_h * tile_w) / (full_height * full_width) * 100
                    print(f"   ℹ️ AW3D30: Partial coverage ({coverage:.0f}%), padding with NaN")
                else:
                    data = tile_data
        else:
            # Multiple tiles - merge first
            datasets = [rasterio.open(f) for f in downloaded_files]
            merged_data, merged_transform = merge(datasets, bounds=(west, south, east, north))
            
            for ds in datasets:
                ds.close()
            
            if merged_data.ndim == 3:
                merged_data = merged_data[0]
            
            data = merged_data
        
        # Validate we got actual data
        if data.size == 0 or data.shape[0] == 0 or data.shape[1] == 0:
            print(f"   ⚠️ AW3D30: Empty data after clipping (shape={data.shape})")
            return None
        
        # Convert to float and handle nodata
        data = data.astype(np.float32)
        data[data == -9999] = np.nan
        data[data < -500] = np.nan
        
        # Ensure correct orientation (north at top)
        # JAXA tiles may have inverted y-axis; flip if needed
        # Standard convention: first row = northernmost
        data = np.flipud(data)
        
        # Resample if target shape specified
        if target_shape is not None and data.shape != target_shape:
            zoom_factors = (target_shape[0] / data.shape[0], target_shape[1] / data.shape[1])
            data = zoom(data, zoom_factors, order=1)
        
        print(f"   ✅ AW3D30 fetched: {data.shape}")
        return data
        
    except Exception as e:
        print(f"   ❌ AW3D30 processing failed: {e}")
        return None

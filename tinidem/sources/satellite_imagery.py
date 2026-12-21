"""
Satellite imagery fetching for terrain visualization.

Fetches real satellite imagery from free tile services to use as
terrain texture instead of computed biome colors.

Supported sources:
- ESRI World Imagery (free, no API key)
- Mapbox Satellite (requires API key, higher quality)
- Bing Maps Aerial (requires API key)
"""

import io
import math
import ssl
import time
from typing import Optional, Tuple
from urllib.request import urlopen, Request
from urllib.error import HTTPError, URLError
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

_http_local = threading.local()


class TileNotFound(Exception):
    """The server says the tile does not exist (HTTP 404); retrying won't help."""


def http_get_bytes(url: str, user_agent: str, timeout: float = 30, ssl_context=None) -> bytes:
    """GET a URL and return the body.

    Uses a per-thread pooled requests.Session when available (connection reuse makes
    tile downloads much faster and copes better with proxies), else urllib.
    Raises TileNotFound on HTTP 404.
    """
    if HAS_REQUESTS:
        session = getattr(_http_local, "session", None)
        if session is None:
            session = _http_local.session = requests.Session()
        resp = session.get(url, headers={"User-Agent": user_agent}, timeout=timeout)
        if resp.status_code == 404:
            raise TileNotFound(url)
        resp.raise_for_status()
        return resp.content
    req = Request(url)
    req.add_header('User-Agent', user_agent)
    try:
        with urlopen(req, context=ssl_context, timeout=timeout) as response:
            return response.read()
    except HTTPError as e:
        if e.code == 404:
            raise TileNotFound(url) from e
        raise

import numpy as np

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

from ..config import get_config

# Attempts per map tile (transient IncompleteRead / connection resets are common)
TILE_RETRIES = 4

# Metres per degree of latitude, the same constant every DEM source uses for
# its lat/lon box, so imagery and DEMs cover exactly the same area.
METERS_PER_DEG = 111320.0


def lat_lon_to_tile(lat: float, lon: float, zoom: int) -> Tuple[int, int]:
    """
    Convert lat/lon to tile coordinates at a given zoom level.
    
    Uses Web Mercator (EPSG:3857) tile scheme.
    
    Args:
        lat: Latitude in degrees
        lon: Longitude in degrees
        zoom: Zoom level (0-19)
        
    Returns:
        Tuple of (tile_x, tile_y)
    """
    n = 2 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return x, y


def tile_to_lat_lon(x: int, y: int, zoom: int) -> Tuple[float, float]:
    """
    Convert tile coordinates to lat/lon (northwest corner of tile).
    
    Args:
        x: Tile X coordinate
        y: Tile Y coordinate
        zoom: Zoom level
        
    Returns:
        Tuple of (lat, lon) in degrees
    """
    n = 2 ** zoom
    lon = x / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * y / n)))
    lat = math.degrees(lat_rad)
    return lat, lon


def meters_per_pixel_at_lat(lat: float, zoom: int) -> float:
    """
    Calculate meters per pixel at a given latitude and zoom level.
    
    Args:
        lat: Latitude in degrees
        zoom: Zoom level
        
    Returns:
        Meters per pixel
    """
    # Earth circumference at equator in meters
    earth_circumference = 40075016.686
    # Pixels per tile
    tile_size = 256
    
    # At zoom level z, there are 2^z tiles across the world
    # Each tile is 256 pixels
    # At equator, ground resolution = circumference / (2^z * 256)
    # Adjusted for latitude by cos(lat)
    return earth_circumference * math.cos(math.radians(lat)) / (2 ** zoom * tile_size)


class SatelliteImagerySource:
    """Base class for satellite imagery sources."""
    
    name = "Base"
    requires_api_key = False
    tile_size = 256
    max_zoom = 19
    
    def __init__(self):
        self._ssl_context = self._create_ssl_context()
    
    def _create_ssl_context(self) -> ssl.SSLContext:
        """Create SSL context for HTTPS requests."""
        ctx = ssl.create_default_context()
        return ctx
    
    def get_tile_url(self, x: int, y: int, zoom: int) -> str:
        """Get URL for a specific tile. Override in subclasses."""
        raise NotImplementedError
    
    def fetch_tile(self, x: int, y: int, zoom: int) -> Optional[np.ndarray]:
        """
        Fetch a single tile as RGB array.
        
        Args:
            x: Tile X coordinate
            y: Tile Y coordinate
            zoom: Zoom level
            
        Returns:
            RGB array (256, 256, 3) or None if failed
        """
        if not HAS_PIL:
            return None
        
        url = self.get_tile_url(x, y, zoom)
        
        from PIL import Image as PILImage

        last_error = None
        for attempt in range(TILE_RETRIES):
            try:
                image_data = http_get_bytes(url, 'TerrainTool/1.0 (terrain visualization)',
                                            ssl_context=self._ssl_context)
                image = PILImage.open(io.BytesIO(image_data))
                return np.array(image.convert('RGB'))
            except TileNotFound as e:
                last_error = e
                break  # tile does not exist; retrying won't help
            except Exception as e:
                last_error = e
                time.sleep(0.5 * 2 ** attempt)
        print(f"   ⚠️  Failed to fetch tile ({x}, {y}) after {TILE_RETRIES} tries: {last_error}")
        return None
    
    def is_available(self) -> bool:
        """Check if this source is available (API key configured if needed)."""
        return True


class EsriWorldImagery(SatelliteImagerySource):
    """
    ESRI World Imagery - free satellite imagery.
    
    No API key required for basic usage.
    Attribution: Esri, Maxar, Earthstar Geographics, and the GIS User Community
    """
    
    name = "ESRI World Imagery"
    requires_api_key = False
    max_zoom = 19
    
    def get_tile_url(self, x: int, y: int, zoom: int) -> str:
        return f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{y}/{x}"


class MapboxSatellite(SatelliteImagerySource):
    """
    Mapbox Satellite imagery.
    
    Requires API key. Sign up at: https://www.mapbox.com/
    Free tier: 200,000 tile requests/month
    """
    
    name = "Mapbox Satellite"
    requires_api_key = True
    max_zoom = 19
    
    def __init__(self, api_key: Optional[str] = None):
        super().__init__()
        self._api_key = api_key or self._get_api_key()
    
    def _get_api_key(self) -> Optional[str]:
        """Get Mapbox API key from config."""
        config = get_config()
        return config.get("api_keys", {}).get("mapbox")
    
    def get_tile_url(self, x: int, y: int, zoom: int) -> str:
        return f"https://api.mapbox.com/v4/mapbox.satellite/{zoom}/{x}/{y}@2x.png?access_token={self._api_key}"
    
    def is_available(self) -> bool:
        return bool(self._api_key)


class BingMapsAerial(SatelliteImagerySource):
    """
    Bing Maps Aerial imagery.
    
    Requires API key. Sign up at: https://www.bingmapsportal.com/
    """
    
    name = "Bing Maps"
    requires_api_key = True
    max_zoom = 19
    
    def __init__(self, api_key: Optional[str] = None):
        super().__init__()
        self._api_key = api_key or self._get_api_key()
    
    def _get_api_key(self) -> Optional[str]:
        """Get Bing API key from config."""
        config = get_config()
        return config.get("api_keys", {}).get("bing_maps")
    
    def _tile_to_quadkey(self, x: int, y: int, zoom: int) -> str:
        """Convert tile coordinates to Bing Maps quadkey."""
        quadkey = ""
        for i in range(zoom, 0, -1):
            digit = 0
            mask = 1 << (i - 1)
            if (x & mask) != 0:
                digit += 1
            if (y & mask) != 0:
                digit += 2
            quadkey += str(digit)
        return quadkey
    
    def get_tile_url(self, x: int, y: int, zoom: int) -> str:
        quadkey = self._tile_to_quadkey(x, y, zoom)
        return f"https://ecn.t0.tiles.virtualearth.net/tiles/a{quadkey}.jpeg?g=1&key={self._api_key}"
    
    def is_available(self) -> bool:
        return bool(self._api_key)


def get_satellite_source(source_name: Optional[str] = None) -> SatelliteImagerySource:
    """
    Get a satellite imagery source by name or auto-select best available.
    
    Args:
        source_name: 'esri', 'mapbox', 'bing', or None for auto
        
    Returns:
        SatelliteImagerySource instance
    """
    if source_name:
        source_name = source_name.lower()
        if source_name == "esri":
            return EsriWorldImagery()
        elif source_name == "mapbox":
            return MapboxSatellite()
        elif source_name == "bing":
            return BingMapsAerial()
    
    # Auto-select: prefer sources with API keys configured, fall back to ESRI
    mapbox = MapboxSatellite()
    if mapbox.is_available():
        return mapbox
    
    bing = BingMapsAerial()
    if bing.is_available():
        return bing
    
    # Default to ESRI (always available)
    return EsriWorldImagery()


def fetch_satellite_imagery(
    lat: float,
    lon: float,
    radius_m: float,
    height_map_shape: Tuple[int, int],
    source: Optional[str] = None,
    zoom: Optional[int] = None
) -> Optional[np.ndarray]:
    """
    Fetch satellite imagery for a terrain area.
    
    Args:
        lat: Center latitude
        lon: Center longitude
        radius_m: Radius in meters
        height_map_shape: Shape of height map (rows, cols) to match
        source: Imagery source name ('esri', 'mapbox', 'bing') or None for auto
        zoom: Specific zoom level, or None for auto based on resolution
        
    Returns:
        RGB array matching height_map_shape, or None if failed
    """
    if not HAS_PIL:
        print("   ⚠️  PIL/Pillow not installed - satellite imagery unavailable")
        print("      Install with: pip install Pillow")
        return None
    
    # Get imagery source
    imagery_source = get_satellite_source(source)
    print(f"   🛰️  Fetching satellite imagery from {imagery_source.name}...")
    
    # Calculate bounds
    lat_deg_per_m = 1 / METERS_PER_DEG
    lon_deg_per_m = 1 / (METERS_PER_DEG * math.cos(math.radians(lat)))
    
    min_lat = lat - radius_m * lat_deg_per_m
    max_lat = lat + radius_m * lat_deg_per_m
    min_lon = lon - radius_m * lon_deg_per_m
    max_lon = lon + radius_m * lon_deg_per_m
    
    # Determine zoom level based on output resolution
    # We want just enough tiles to cover the target resolution (height_map_shape)
    # with a small margin for quality
    target_pixels = max(height_map_shape) * 1.5  # 50% extra for quality margin
    
    if zoom is None:
        # Find the minimum zoom level that gives us enough pixels
        # At each zoom, calculate how many pixels we'd get after cropping
        tile_size = imagery_source.tile_size  # typically 256
        
        for test_zoom in range(1, imagery_source.max_zoom + 1):
            # Calculate meters per pixel at this zoom
            mpp = meters_per_pixel_at_lat(lat, test_zoom)
            # Calculate how many pixels would cover our area
            area_width_m = 2 * radius_m
            pixels_for_area = area_width_m / mpp
            
            if pixels_for_area >= target_pixels:
                zoom = test_zoom
                break
        else:
            zoom = imagery_source.max_zoom
    
    # Get tile range
    min_tile_x, max_tile_y = lat_lon_to_tile(min_lat, min_lon, zoom)
    max_tile_x, min_tile_y = lat_lon_to_tile(max_lat, max_lon, zoom)
    
    # Ensure proper ordering
    if min_tile_x > max_tile_x:
        min_tile_x, max_tile_x = max_tile_x, min_tile_x
    if min_tile_y > max_tile_y:
        min_tile_y, max_tile_y = max_tile_y, min_tile_y
    
    # Calculate total tiles
    num_tiles_x = max_tile_x - min_tile_x + 1
    num_tiles_y = max_tile_y - min_tile_y + 1
    total_tiles = num_tiles_x * num_tiles_y
    
    print(f"      Zoom level: {zoom}, tiles: {num_tiles_x}x{num_tiles_y} = {total_tiles}")
    
    # Fetch tiles in parallel
    tile_size = imagery_source.tile_size
    composite_width = num_tiles_x * tile_size
    composite_height = num_tiles_y * tile_size
    composite = np.zeros((composite_height, composite_width, 3), dtype=np.uint8)
    
    def fetch_and_place(args):
        tx, ty, px, py = args
        tile = imagery_source.fetch_tile(tx, ty, zoom)
        return (px, py, tile)
    
    # Build list of tiles to fetch
    fetch_args = []
    for ty in range(min_tile_y, max_tile_y + 1):
        for tx in range(min_tile_x, max_tile_x + 1):
            px = (tx - min_tile_x) * tile_size
            py = (ty - min_tile_y) * tile_size
            fetch_args.append((tx, ty, px, py))
    
    # Fetch tiles with progress
    fetched = 0
    missing = 0
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(fetch_and_place, args): args for args in fetch_args}
        
        for future in as_completed(futures):
            px, py, tile = future.result()
            if tile is not None:
                # Handle tile size mismatch
                th, tw = tile.shape[:2]
                composite[py:py+th, px:px+tw] = tile
            else:
                missing += 1
            fetched += 1
            if fetched % 10 == 0 or fetched == total_tiles:
                print(f"\r      Progress: {fetched}/{total_tiles} tiles", end='', flush=True)
    
    print()  # Newline after progress

    if missing:
        # A mosaic with black holes is worse than no imagery: the model treats
        # a missing source as dropped, but would learn from black patches.
        print(f"   ⚠️  {missing}/{total_tiles} imagery tiles unavailable; returning None")
        return None
    
    # Calculate pixel bounds for cropping
    # We need to crop the composite to exactly match our lat/lon bounds
    nw_lat, nw_lon = tile_to_lat_lon(min_tile_x, min_tile_y, zoom)
    se_lat, se_lon = tile_to_lat_lon(max_tile_x + 1, max_tile_y + 1, zoom)
    
    # Pixel coordinates for our bounds within the composite
    px_per_deg_lon = composite_width / (se_lon - nw_lon)
    px_per_deg_lat = composite_height / (nw_lat - se_lat)
    
    crop_left = int((min_lon - nw_lon) * px_per_deg_lon)
    crop_right = int((max_lon - nw_lon) * px_per_deg_lon)
    crop_top = int((nw_lat - max_lat) * px_per_deg_lat)
    crop_bottom = int((nw_lat - min_lat) * px_per_deg_lat)
    
    # Clamp to valid range
    crop_left = max(0, min(crop_left, composite_width - 1))
    crop_right = max(crop_left + 1, min(crop_right, composite_width))
    crop_top = max(0, min(crop_top, composite_height - 1))
    crop_bottom = max(crop_top + 1, min(crop_bottom, composite_height))
    
    cropped = composite[crop_top:crop_bottom, crop_left:crop_right]
    
    print(f"      Composite: {composite_width}x{composite_height}, cropped: {cropped.shape[1]}x{cropped.shape[0]}")
    
    # Resize to match height map shape (may be upsampling or downsampling)
    from PIL import Image
    img = Image.fromarray(cropped)
    img = img.resize((height_map_shape[1], height_map_shape[0]), Image.Resampling.LANCZOS)
    
    result = np.array(img)
    
    # Flip vertically to match DEM orientation convention
    # (DEM data is typically stored with origin at bottom-left, 
    #  while image tiles have origin at top-left)
    result = np.flip(result, axis=0)
    
    print(f"   ✅ Satellite imagery: {result.shape[1]}x{result.shape[0]} pixels (from {cropped.shape[1]}x{cropped.shape[0]} source)")
    
    return result


def apply_satellite_texture_to_terrain(
    height_map: np.ndarray,
    satellite_rgb: np.ndarray,
    shading_strength: float = 0.3
) -> np.ndarray:
    """
    Apply satellite imagery as texture to terrain with hillshading.
    
    Args:
        height_map: 2D elevation array
        satellite_rgb: RGB satellite imagery array (H, W, 3)
        shading_strength: How much hillshading to apply (0-1)
        
    Returns:
        RGB array with shaded satellite texture
    """
    # Normalize satellite to 0-1 range
    rgb = satellite_rgb.astype(np.float32) / 255.0
    
    # Calculate hillshade
    from matplotlib.colors import LightSource
    ls = LightSource(azdeg=315, altdeg=45)
    
    # Handle NaN values for shading calculation
    mean_val = float(np.nanmean(height_map))
    height_clean = np.where(np.isnan(height_map), mean_val, height_map)
    shade = ls.hillshade(height_clean, vert_exag=1.5)
    
    # Apply shading to satellite imagery
    shade_3d = np.dstack([shade, shade, shade])
    shaded_rgb = rgb * (1 - shading_strength) + rgb * shade_3d * shading_strength
    
    # Clamp to valid range and ensure proper format for matplotlib
    # Return as float32 in range 0-1 with explicit RGB (no alpha)
    shaded_rgb = np.clip(shaded_rgb, 0, 1).astype(np.float32)
    
    # Ensure it's exactly 3 channels (RGB, no alpha)
    if shaded_rgb.shape[-1] != 3:
        shaded_rgb = shaded_rgb[..., :3]
    
    return shaded_rgb

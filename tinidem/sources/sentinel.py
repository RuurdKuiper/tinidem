"""
Sentinel imagery fetching for DEM super-resolution training.

Fetches Sentinel-2 RGB and Sentinel-1 SAR imagery using free tile services.

Sources:
- Sentinel-2: EOX Sentinel-2 Cloudless (s2maps.eu) - annual cloudless mosaic
- Sentinel-1: Planetary Computer sentinel-1-rtc (real backscatter, median composite);
  the old DEM-derived proxy (fetch_sentinel1_proxy) is kept for the current model only
"""

import io
import math
from typing import Optional, Tuple
from urllib.request import urlopen, Request
from urllib.error import HTTPError, URLError
from concurrent.futures import ThreadPoolExecutor, as_completed
import ssl
import time

import numpy as np

try:
    from PIL import Image as PILImage
    HAS_PIL = True
except ImportError:
    PILImage = None
    HAS_PIL = False


# Same lat/lon box as the DEM sources (terrain_tool uses 111,320 m/deg everywhere).
# Orientation: every fetcher in this module returns row 0 = SOUTH (model space),
# matching the input DEMs; flip with np.flipud for GeoTIFF / north-up use.
METERS_PER_DEG = 111320.0

# Attempts per map tile (transient connection resets are common)
TILE_RETRIES = 4


def lat_lon_to_tile(lat: float, lon: float, zoom: int) -> Tuple[int, int]:
    """Convert lat/lon to tile coordinates (Web Mercator / EPSG:3857)."""
    n = 2 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return x, y


def tile_to_lat_lon(x: int, y: int, zoom: int) -> Tuple[float, float]:
    """Convert tile coordinates to lat/lon (northwest corner)."""
    n = 2 ** zoom
    lon = x / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * y / n)))
    lat = math.degrees(lat_rad)
    return lat, lon


def meters_per_pixel(lat: float, zoom: int) -> float:
    """Calculate meters per pixel at given latitude and zoom."""
    earth_circumference = 40075016.686
    return earth_circumference * math.cos(math.radians(lat)) / (2 ** zoom * 256)


class Sentinel2Cloudless:
    """
    Sentinel-2 Cloudless imagery from EOX (s2maps.eu).
    
    Provides annual cloudless mosaics at 10m resolution.
    Free for non-commercial use, no API key required.
    
    URL format: https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2021_3857/default/g/{z}/{y}/{x}.jpg
    """
    
    name = "Sentinel-2 Cloudless"
    tile_size = 256
    max_zoom = 14  # ~10m resolution at equator
    
    def get_tile_url(self, x: int, y: int, zoom: int) -> str:
        """Get URL for a specific tile."""
        # EOX Sentinel-2 Cloudless WMTS
        return f"https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2021_3857/default/g/{zoom}/{y}/{x}.jpg"
    
    def fetch_tile(self, x: int, y: int, zoom: int) -> Optional[np.ndarray]:
        """Fetch a single tile."""
        url = self.get_tile_url(x, y, zoom)
        
        from .satellite_imagery import http_get_bytes, TileNotFound
        ctx = ssl.create_default_context()  # certificate verification on
        for attempt in range(TILE_RETRIES):
            try:
                data = http_get_bytes(url, 'Mozilla/5.0', ssl_context=ctx)
                img = PILImage.open(io.BytesIO(data))
                return np.array(img)
            except TileNotFound:
                break
            except Exception:
                time.sleep(0.5 * 2 ** attempt)
        return None


def fetch_sentinel2(
    lat: float,
    lon: float,
    radius_m: float,
    output_size: Tuple[int, int],
    zoom: Optional[int] = None,
) -> Optional[np.ndarray]:
    """
    Fetch Sentinel-2 cloudless imagery.
    
    Args:
        lat: Center latitude
        lon: Center longitude
        radius_m: Radius in meters
        output_size: Output array size (height, width)
        zoom: Zoom level (auto if None)
        
    Returns:
        Grayscale array of shape output_size, or None if failed
    """
    if not HAS_PIL:
        return None
    
    source = Sentinel2Cloudless()
    
    # Calculate bounds
    lat_deg_per_m = 1 / METERS_PER_DEG
    lon_deg_per_m = 1 / (METERS_PER_DEG * math.cos(math.radians(lat)))
    
    min_lat = lat - radius_m * lat_deg_per_m
    max_lat = lat + radius_m * lat_deg_per_m
    min_lon = lon - radius_m * lon_deg_per_m
    max_lon = lon + radius_m * lon_deg_per_m
    
    # Auto zoom based on target resolution
    if zoom is None:
        target_pixels = max(output_size) * 1.5
        for test_zoom in range(1, source.max_zoom + 1):
            mpp = meters_per_pixel(lat, test_zoom)
            area_width_m = 2 * radius_m
            pixels_for_area = area_width_m / mpp
            if pixels_for_area >= target_pixels:
                zoom = test_zoom
                break
        else:
            zoom = source.max_zoom
    
    # Get tile range
    min_tile_x, max_tile_y = lat_lon_to_tile(min_lat, min_lon, zoom)
    max_tile_x, min_tile_y = lat_lon_to_tile(max_lat, max_lon, zoom)
    
    if min_tile_x > max_tile_x:
        min_tile_x, max_tile_x = max_tile_x, min_tile_x
    if min_tile_y > max_tile_y:
        min_tile_y, max_tile_y = max_tile_y, min_tile_y
    
    num_tiles_x = max_tile_x - min_tile_x + 1
    num_tiles_y = max_tile_y - min_tile_y + 1
    
    # Create composite
    tile_size = source.tile_size
    composite_width = num_tiles_x * tile_size
    composite_height = num_tiles_y * tile_size
    composite = np.zeros((composite_height, composite_width, 3), dtype=np.uint8)
    
    # Fetch tiles
    def fetch_and_place(args):
        tx, ty, px, py = args
        tile = source.fetch_tile(tx, ty, zoom)
        return (px, py, tile)
    
    fetch_args = []
    for ty in range(min_tile_y, max_tile_y + 1):
        for tx in range(min_tile_x, max_tile_x + 1):
            px = (tx - min_tile_x) * tile_size
            py = (ty - min_tile_y) * tile_size
            fetch_args.append((tx, ty, px, py))
    
    missing = 0
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(fetch_and_place, args): args for args in fetch_args}
        for future in as_completed(futures):
            px, py, tile = future.result()
            if tile is not None:
                th, tw = tile.shape[:2]
                if tile.ndim == 3:
                    composite[py:py+th, px:px+tw] = tile[:, :, :3]
                else:
                    composite[py:py+th, px:px+tw] = np.stack([tile]*3, axis=-1)
            else:
                missing += 1
    if missing:
        # No black holes: a missing source is handled downstream (dropout)
        print(f"   ⚠️  {missing}/{len(fetch_args)} Sentinel-2 tiles unavailable; returning None")
        return None
    
    # Crop to exact bounds
    nw_lat, nw_lon = tile_to_lat_lon(min_tile_x, min_tile_y, zoom)
    se_lat, se_lon = tile_to_lat_lon(max_tile_x + 1, max_tile_y + 1, zoom)
    
    px_per_deg_lon = composite_width / (se_lon - nw_lon)
    px_per_deg_lat = composite_height / (nw_lat - se_lat)
    
    crop_left = int((min_lon - nw_lon) * px_per_deg_lon)
    crop_right = int((max_lon - nw_lon) * px_per_deg_lon)
    crop_top = int((nw_lat - max_lat) * px_per_deg_lat)
    crop_bottom = int((nw_lat - min_lat) * px_per_deg_lat)
    
    crop_left = max(0, min(crop_left, composite_width - 1))
    crop_right = max(crop_left + 1, min(crop_right, composite_width))
    crop_top = max(0, min(crop_top, composite_height - 1))
    crop_bottom = max(crop_top + 1, min(crop_bottom, composite_height))
    
    cropped = composite[crop_top:crop_bottom, crop_left:crop_right]
    
    # Resize to output size
    img = PILImage.fromarray(cropped)
    img = img.resize((output_size[1], output_size[0]), PILImage.Resampling.LANCZOS)
    result = np.array(img)
    
    # Flip to match DEM orientation
    result = np.flip(result, axis=0)
    
    # Convert to grayscale (luminance)
    if result.ndim == 3:
        result = 0.299 * result[:, :, 0] + 0.587 * result[:, :, 1] + 0.114 * result[:, :, 2]
    
    return result.astype(np.float32) / 255.0


def fetch_sentinel2_rgb(
    lat: float,
    lon: float,
    radius_m: float,
    output_size: Tuple[int, int],
    zoom: Optional[int] = None,
) -> Optional[np.ndarray]:
    """
    Fetch Sentinel-2 cloudless imagery as RGB (3 channels).
    
    Same as fetch_sentinel2 but keeps RGB instead of converting to grayscale.
    
    Args:
        lat: Center latitude
        lon: Center longitude
        radius_m: Radius in meters
        output_size: Output array size (height, width)
        zoom: Zoom level (auto if None)
        
    Returns:
        RGB array of shape (H, W, 3) normalized to [0, 1], or None if failed
    """
    if not HAS_PIL:
        return None
    
    source = Sentinel2Cloudless()
    
    # Calculate bounds
    lat_deg_per_m = 1 / METERS_PER_DEG
    lon_deg_per_m = 1 / (METERS_PER_DEG * math.cos(math.radians(lat)))
    
    min_lat = lat - radius_m * lat_deg_per_m
    max_lat = lat + radius_m * lat_deg_per_m
    min_lon = lon - radius_m * lon_deg_per_m
    max_lon = lon + radius_m * lon_deg_per_m
    
    # Auto zoom based on target resolution
    if zoom is None:
        target_pixels = max(output_size) * 1.5
        for test_zoom in range(1, source.max_zoom + 1):
            mpp = meters_per_pixel(lat, test_zoom)
            area_width_m = 2 * radius_m
            pixels_for_area = area_width_m / mpp
            if pixels_for_area >= target_pixels:
                zoom = test_zoom
                break
        else:
            zoom = source.max_zoom
    
    # Get tile range
    min_tile_x, max_tile_y = lat_lon_to_tile(min_lat, min_lon, zoom)
    max_tile_x, min_tile_y = lat_lon_to_tile(max_lat, max_lon, zoom)
    
    if min_tile_x > max_tile_x:
        min_tile_x, max_tile_x = max_tile_x, min_tile_x
    if min_tile_y > max_tile_y:
        min_tile_y, max_tile_y = max_tile_y, min_tile_y
    
    num_tiles_x = max_tile_x - min_tile_x + 1
    num_tiles_y = max_tile_y - min_tile_y + 1
    
    # Create composite
    tile_size = source.tile_size
    composite_width = num_tiles_x * tile_size
    composite_height = num_tiles_y * tile_size
    composite = np.zeros((composite_height, composite_width, 3), dtype=np.uint8)
    
    # Fetch tiles
    def fetch_and_place(args):
        tx, ty, px, py = args
        tile = source.fetch_tile(tx, ty, zoom)
        return (px, py, tile)
    
    fetch_args = []
    for ty in range(min_tile_y, max_tile_y + 1):
        for tx in range(min_tile_x, max_tile_x + 1):
            px = (tx - min_tile_x) * tile_size
            py = (ty - min_tile_y) * tile_size
            fetch_args.append((tx, ty, px, py))
    
    missing = 0
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(fetch_and_place, args): args for args in fetch_args}
        for future in as_completed(futures):
            px, py, tile = future.result()
            if tile is not None:
                th, tw = tile.shape[:2]
                if tile.ndim == 3:
                    composite[py:py+th, px:px+tw] = tile[:, :, :3]
                else:
                    composite[py:py+th, px:px+tw] = np.stack([tile]*3, axis=-1)
            else:
                missing += 1
    if missing:
        # No black holes: a missing source is handled downstream (dropout)
        print(f"   ⚠️  {missing}/{len(fetch_args)} Sentinel-2 tiles unavailable; returning None")
        return None
    
    # Crop to exact bounds
    nw_lat, nw_lon = tile_to_lat_lon(min_tile_x, min_tile_y, zoom)
    se_lat, se_lon = tile_to_lat_lon(max_tile_x + 1, max_tile_y + 1, zoom)
    
    px_per_deg_lon = composite_width / (se_lon - nw_lon)
    px_per_deg_lat = composite_height / (nw_lat - se_lat)
    
    crop_left = int((min_lon - nw_lon) * px_per_deg_lon)
    crop_right = int((max_lon - nw_lon) * px_per_deg_lon)
    crop_top = int((nw_lat - max_lat) * px_per_deg_lat)
    crop_bottom = int((nw_lat - min_lat) * px_per_deg_lat)
    
    crop_left = max(0, min(crop_left, composite_width - 1))
    crop_right = max(crop_left + 1, min(crop_right, composite_width))
    crop_top = max(0, min(crop_top, composite_height - 1))
    crop_bottom = max(crop_top + 1, min(crop_bottom, composite_height))
    
    cropped = composite[crop_top:crop_bottom, crop_left:crop_right]
    
    # Resize to output size
    img = PILImage.fromarray(cropped)
    img = img.resize((output_size[1], output_size[0]), PILImage.Resampling.LANCZOS)
    result = np.array(img)
    
    # Flip to match DEM orientation
    result = np.flip(result, axis=0)
    
    # Return RGB normalized to [0, 1]
    return result.astype(np.float32) / 255.0


def estimate_vegetation_mask(
    rgb: np.ndarray,
    threshold: float = 0.1,
) -> np.ndarray:
    """
    Estimate vegetation mask from RGB imagery.
    
    Uses Excess Green Index (ExG) as a proxy for NDVI since we don't have NIR.
    ExG = 2*g - r - b where r,g,b are normalized chromatic coordinates.
    
    This is less accurate than true NDVI but works reasonably well for
    distinguishing green vegetation from bare earth/rock.
    
    Args:
        rgb: RGB array of shape (H, W, 3) with values in [0, 1]
        threshold: ExG threshold for vegetation (higher = stricter)
        
    Returns:
        Boolean mask where True = vegetation, False = bare earth
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB array of shape (H, W, 3), got {rgb.shape}")
    
    # Normalize to chromatic coordinates
    rgb_sum = rgb.sum(axis=2, keepdims=True) + 1e-8
    r = rgb[:, :, 0] / rgb_sum[:, :, 0]
    g = rgb[:, :, 1] / rgb_sum[:, :, 0]
    b = rgb[:, :, 2] / rgb_sum[:, :, 0]
    
    # Excess Green Index
    exg = 2 * g - r - b
    
    # Create vegetation mask
    veg_mask = exg > threshold
    
    return veg_mask


def compute_vegetation_index(
    rgb: np.ndarray,
) -> np.ndarray:
    """
    Compute continuous vegetation index from RGB imagery.
    
    Returns Excess Green Index (ExG) normalized to roughly [0, 1] range.
    Higher values = more likely vegetation.
    
    Args:
        rgb: RGB array of shape (H, W, 3) with values in [0, 1]
        
    Returns:
        Vegetation index array of shape (H, W)
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB array of shape (H, W, 3), got {rgb.shape}")
    
    # Normalize to chromatic coordinates
    rgb_sum = rgb.sum(axis=2, keepdims=True) + 1e-8
    r = rgb[:, :, 0] / rgb_sum[:, :, 0]
    g = rgb[:, :, 1] / rgb_sum[:, :, 0]
    b = rgb[:, :, 2] / rgb_sum[:, :, 0]
    
    # Excess Green Index: ranges roughly from -1 to 1
    exg = 2 * g - r - b
    
    # Normalize to [0, 1] range
    # ExG typically ranges from about -0.5 (bare) to 0.5 (vegetation)
    exg_norm = np.clip((exg + 0.5) / 1.0, 0, 1)
    
    return exg_norm.astype(np.float32)


def synthesize_sar_from_dem(
    dem: np.ndarray,
    azimuth_deg: float = -45,
    incidence_deg: float = 35,
) -> np.ndarray:
    """
    Synthesize SAR-like backscatter from DEM.
    
    Real SAR imagery depends on many factors (surface roughness, moisture, etc.)
    that we don't have. This creates a proxy based on:
    - Local slope (foreshortening/layover effects)
    - Aspect relative to look direction
    - Simple shadow detection
    
    Args:
        dem: Elevation array
        azimuth_deg: SAR look direction (degrees from North, clockwise)
        incidence_deg: Incidence angle from vertical
        
    Returns:
        Synthetic SAR intensity in range [0, 1]
    """
    # Calculate gradients
    dy, dx = np.gradient(dem)
    
    # Calculate slope and aspect
    slope = np.arctan(np.sqrt(dx**2 + dy**2))
    aspect = np.arctan2(-dx, dy)  # Aspect relative to north
    
    # SAR look direction in radians
    look_az = np.radians(azimuth_deg)
    look_inc = np.radians(incidence_deg)
    
    # Calculate local incidence angle
    # cos(local_inc) = cos(slope) * cos(look_inc) + sin(slope) * sin(look_inc) * cos(aspect - look_az)
    cos_local_inc = (
        np.cos(slope) * np.cos(look_inc) + 
        np.sin(slope) * np.sin(look_inc) * np.cos(aspect - look_az)
    )
    
    # Radar backscatter approximation (simplified)
    # Higher backscatter for slopes facing the radar
    # Lower for slopes facing away (shadow regions)
    backscatter = np.clip(cos_local_inc, 0, 1)
    
    # Add some "speckle" noise (characteristic of SAR)
    np.random.seed(42)  # Reproducible
    speckle = np.random.exponential(scale=1.0, size=dem.shape)
    speckle = speckle / speckle.max()
    
    # Combine (reduce speckle influence)
    sar = 0.7 * backscatter + 0.3 * backscatter * speckle
    
    # Normalize to [0, 1]
    sar = (sar - sar.min()) / (sar.max() - sar.min() + 1e-8)
    
    return sar.astype(np.float32)


def fetch_sentinel1_proxy(
    dem: np.ndarray,
    output_size: Tuple[int, int],
) -> np.ndarray:
    """
    Create Sentinel-1 SAR proxy from DEM.
    
    Since real Sentinel-1 data requires complex processing (GRD products, 
    terrain correction, etc.), we use a synthesized version based on
    DEM slope/aspect as a proxy that captures terrain structure.
    
    For a production model, consider:
    - Google Earth Engine for processed S1 GRD
    - Copernicus Data Space (free, registration required)
    - AWS Open Data S1 GRD
    
    Args:
        dem: Input DEM at any resolution
        output_size: Output array size (height, width)
        
    Returns:
        Synthetic SAR array of shape output_size
    """
    from scipy.ndimage import zoom
    
    # Synthesize SAR from DEM
    sar = synthesize_sar_from_dem(dem)
    
    # Resample to output size if needed
    if sar.shape != output_size:
        zoom_factors = (output_size[0] / sar.shape[0], output_size[1] / sar.shape[1])
        sar = zoom(sar, zoom_factors, order=1)
    
    return sar


# =============================================================================
# Real Sentinel-1 backscatter (Planetary Computer, sentinel-1-rtc)
# =============================================================================

PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
S1_RTC_COLLECTION = "sentinel-1-rtc"

# Fixed dB ranges used to scale backscatter to [0, 1]. Fixed (not per-tile) so values are
# comparable between samples and between training and inference.
S1_DB_RANGE = {
    "vv": (-25.0, 5.0),
    "vh": (-32.0, -5.0),
}

# Default compositing period: two full years, so a composite does not depend on the
# acquisitions of a single season or satellite (Sentinel-1B failed in Dec 2021, 1C launched 2024).
S1_DEFAULT_DATE_RANGE = "2023-01-01/2024-12-31"


def _s1_months_for_latitude(lat: float) -> Optional[Tuple[int, ...]]:
    """Snow-free 'summer' months for a latitude (None = use all months).

    Snow and frozen ground change C-band backscatter strongly, so outside the tropics only
    the local summer is used: Jun-Sep in the northern, Dec-Mar in the southern hemisphere.
    """
    if abs(lat) < 23.5:
        return None
    return (6, 7, 8, 9) if lat > 0 else (12, 1, 2, 3)


def fetch_sentinel1_rtc(
    lat: float,
    lon: float,
    radius_m: float,
    output_size: Tuple[int, int],
    polarizations: Tuple[str, ...] = ("vv", "vh"),
    date_range: str = S1_DEFAULT_DATE_RANGE,
    months: Optional[Tuple[int, ...]] = "auto",
    max_scenes: int = 12,
    min_valid_fraction: float = 0.5,
    max_workers: int = 6,
    return_db: bool = False,
) -> Optional[np.ndarray]:
    """
    Fetch real Sentinel-1 backscatter as a multi-scene median composite.

    Uses the Radiometrically Terrain Corrected (RTC) Sentinel-1 product on Microsoft
    Planetary Computer (collection ``sentinel-1-rtc``, 10 m, IW mode, CC-BY-4.0;
    "Contains modified Copernicus Sentinel data, processed by Catalyst"). Reading uses
    anonymous SAS tokens; if Planetary Computer requires an account, set the
    ``PC_SDK_SUBSCRIPTION_KEY`` environment variable.

    A single SAR scene is dominated by speckle, and steep slopes facing away from the
    satellite have no data (shadow/layover). The function therefore takes the per-pixel
    median, in dB, of up to ``max_scenes`` acquisitions from both orbit directions.

    The output grid matches :func:`fetch_sentinel2_rgb`: the same lat/lon box
    (``radius_m`` converted with 111 km per degree) and the same orientation
    (row 0 = south edge).

    Args:
        lat, lon: Center coordinates (degrees).
        radius_m: Half the box size in meters.
        output_size: Output (height, width) in pixels.
        polarizations: Bands to return, in order (any of "vv", "vh", "hh", "hv").
        date_range: STAC datetime range to search.
        months: Months to use; "auto" picks snow-free months for the latitude,
            None uses all months.
        max_scenes: Maximum number of acquisitions in the median.
        min_valid_fraction: Skip scenes with less valid data than this in the box.
        max_workers: Parallel scene reads.
        return_db: Return calibrated backscatter in dB instead of the [0, 1] scaling.

    Returns:
        Array of shape (H, W, len(polarizations)), float32, scaled to [0, 1] with the
        fixed ranges in ``S1_DB_RANGE`` (or dB if ``return_db``). Pixels without any valid
        observation are NaN. Returns None if nothing could be fetched.
    """
    import warnings

    try:
        import planetary_computer
        import pystac_client
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.transform import from_bounds
        from rasterio.vrt import WarpedVRT
    except ImportError as e:  # pragma: no cover - dependency guard
        warnings.warn(f"Sentinel-1 RTC needs pystac-client, planetary-computer and rasterio: {e}")
        return None

    height, width = output_size
    pols = tuple(p.lower() for p in polarizations)

    # Same box definition as fetch_sentinel2_rgb and the DEM sources
    lat_deg_per_m = 1 / METERS_PER_DEG
    lon_deg_per_m = 1 / (METERS_PER_DEG * math.cos(math.radians(lat)))
    min_lat, max_lat = lat - radius_m * lat_deg_per_m, lat + radius_m * lat_deg_per_m
    min_lon, max_lon = lon - radius_m * lon_deg_per_m, lon + radius_m * lon_deg_per_m
    bbox = [min_lon, min_lat, max_lon, max_lat]
    dst_transform = from_bounds(min_lon, min_lat, max_lon, max_lat, width, height)

    # --- Find acquisitions -------------------------------------------------
    try:
        catalog = pystac_client.Client.open(PC_STAC_URL, modifier=planetary_computer.sign_inplace)
        items = list(catalog.search(
            collections=[S1_RTC_COLLECTION], bbox=bbox, datetime=date_range,
        ).items())
    except Exception as e:
        warnings.warn(f"Sentinel-1 RTC search failed: {e}")
        return None

    if months == "auto":
        months = _s1_months_for_latitude(lat)
    if months is not None:
        items = [it for it in items if it.datetime is not None and it.datetime.month in months]
    items = [it for it in items if all(p in it.assets for p in pols)]
    if not items:
        return None

    # Pick up to max_scenes spread evenly over time, so both orbit directions and the whole
    # period are represented rather than only the first acquisitions returned.
    items.sort(key=lambda it: it.datetime)
    if len(items) > max_scenes:
        idx = np.linspace(0, len(items) - 1, max_scenes).round().astype(int)
        items = [items[i] for i in sorted(set(idx))]

    # --- Read each scene onto the target grid -------------------------------
    def read_scene(item):
        bands = []
        for p in pols:
            with rasterio.open(item.assets[p].href) as src:
                with WarpedVRT(
                    src, crs="EPSG:4326", transform=dst_transform, width=width, height=height,
                    resampling=Resampling.bilinear, src_nodata=src.nodata, nodata=np.nan,
                    dtype="float32",
                ) as vrt:
                    arr = vrt.read(1)
            arr[~np.isfinite(arr) | (arr <= 0)] = np.nan  # linear power; <= 0 is no data
            bands.append(10.0 * np.log10(arr))
        stack = np.stack(bands, axis=-1)
        valid = float(np.isfinite(stack).all(axis=-1).mean())
        return stack if valid >= min_valid_fraction else None

    scenes = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(read_scene, it) for it in items]
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as e:
                warnings.warn(f"Sentinel-1 RTC scene read failed: {e}")
                continue
            if result is not None:
                scenes.append(result)

    if not scenes:
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN pixels
        composite_db = np.nanmedian(np.stack(scenes, axis=0), axis=0)

    # Row 0 = south, to match fetch_sentinel2_rgb / the DEM arrays
    composite_db = np.flip(composite_db, axis=0)

    if return_db:
        return np.ascontiguousarray(composite_db, dtype=np.float32)

    out = np.empty_like(composite_db, dtype=np.float32)
    for i, p in enumerate(pols):
        lo, hi = S1_DB_RANGE.get(p, (-30.0, 5.0))
        out[..., i] = np.clip((composite_db[..., i] - lo) / (hi - lo), 0.0, 1.0)
    out[~np.isfinite(composite_db)] = np.nan
    return out


def _pc_grid(lat: float, lon: float, radius_m: float, output_size: Tuple[int, int]):
    """Box and target transform shared by all sources: lat/lon box, 111 320 m per degree."""
    from rasterio.transform import from_bounds
    height, width = output_size
    dlat = radius_m / METERS_PER_DEG
    dlon = radius_m / (METERS_PER_DEG * math.cos(math.radians(lat)))
    bbox = [lon - dlon, lat - dlat, lon + dlon, lat + dlat]
    return bbox, from_bounds(*bbox, width, height)


def _read_onto_grid(href: str, transform, output_size: Tuple[int, int], resampling, nodata=None) -> np.ndarray:
    """Read one band of a (cloud-optimised) GeoTIFF onto the target EPSG:4326 grid; outside = NaN. North-up."""
    import rasterio
    from rasterio.vrt import WarpedVRT
    height, width = output_size
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
                      GDAL_HTTP_MULTIPLEX="YES", VSI_CACHE="TRUE"), rasterio.open(href) as src:
        with WarpedVRT(src, crs="EPSG:4326", transform=transform, width=width, height=height,
                       resampling=resampling, src_nodata=src.nodata if nodata is None else nodata,
                       nodata=np.nan, dtype="float32") as vrt:
            return vrt.read(1)


# Sentinel-2 L2A reflectance range mapped to [0, 1]
S2_REFLECTANCE_MAX = 0.6
# Scene classification classes that are not clear land/water: no data, saturated, cloud shadow,
# cloud (medium, high), thin cirrus. Snow (11) is kept: in the snow-free months it is mostly glacier ice.
S2_SCL_INVALID = (0, 1, 3, 8, 9, 10)


def fetch_sentinel2_nirswir(
    lat: float,
    lon: float,
    radius_m: float,
    output_size: Tuple[int, int],
    bands: Tuple[str, ...] = ("B08", "B11"),
    date_range: str = S1_DEFAULT_DATE_RANGE,
    months: Optional[Tuple[int, ...]] = "auto",
    max_scenes: int = 3,  # each scene costs ~3 MB of compressed blocks; 3 clear scenes suffice
    max_cloud: float = 30.0,
    max_workers: int = 6,
) -> Optional[np.ndarray]:
    """
    Fetch Sentinel-2 near-infrared (B08, 10 m) and shortwave-infrared (B11, 20 m) reflectance
    as a cloud-masked median composite.

    Uses Sentinel-2 Level-2A on Microsoft Planetary Computer (collection ``sentinel-2-l2a``).
    The ``max_scenes`` scenes with the least cloud in the snow-free months of ``date_range`` are
    read; clouds and shadows are masked with the scene classification (SCL; snow is kept), and the
    per-pixel median is taken. Same box and orientation (row 0 = south) as the other sources.

    Returns (H, W, len(bands)) float32 in [0, 1] (reflectance / ``S2_REFLECTANCE_MAX``), NaN
    where no clear observation exists, or None if nothing could be fetched.
    """
    import warnings
    try:
        import planetary_computer
        import pystac_client
        from rasterio.enums import Resampling
    except ImportError as e:  # pragma: no cover - dependency guard
        warnings.warn(f"Sentinel-2 L2A needs pystac-client, planetary-computer and rasterio: {e}")
        return None

    bbox, transform = _pc_grid(lat, lon, radius_m, output_size)
    try:
        catalog = pystac_client.Client.open(PC_STAC_URL, modifier=planetary_computer.sign_inplace)
        items = list(catalog.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=date_range,
                                    query={"eo:cloud_cover": {"lt": max_cloud}}).items())
    except Exception as e:
        warnings.warn(f"Sentinel-2 L2A search failed: {e}")
        return None
    if months == "auto":
        months = _s1_months_for_latitude(lat)
    if months is not None:
        items = [it for it in items if it.datetime is not None and it.datetime.month in months]
    items = [it for it in items if all(b in it.assets for b in bands + ("SCL",))]
    if not items:
        return None
    items.sort(key=lambda it: it.properties.get("eo:cloud_cover", 100.0))
    items = items[:max_scenes]

    def read_scene(item):
        scl = _read_onto_grid(item.assets["SCL"].href, transform, output_size, Resampling.nearest, nodata=0)
        bad = ~np.isfinite(scl) | np.isin(scl, S2_SCL_INVALID)
        if bad.all():
            return None
        # Processing baseline 04.00 and later adds 1000 to all reflectance values
        offset = 1000.0 if float(item.properties.get("s2:processing_baseline", "0")) >= 4.0 else 0.0
        out = []
        for b in bands:
            dn = _read_onto_grid(item.assets[b].href, transform, output_size, Resampling.bilinear, nodata=0)
            refl = (dn - offset) / 10000.0
            refl[bad] = np.nan
            out.append(refl)
        return np.stack(out, axis=-1)

    scenes = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for fut in as_completed([ex.submit(read_scene, it) for it in items]):
            try:
                r = fut.result()
            except Exception as e:
                warnings.warn(f"Sentinel-2 L2A scene read failed: {e}")
                continue
            if r is not None:
                scenes.append(r)
    if not scenes:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN pixels
        comp = np.nanmedian(np.stack(scenes), axis=0)
    comp = np.flip(comp, axis=0)  # row 0 = south
    out = np.clip(comp / S2_REFLECTANCE_MAX, 0.0, 1.0).astype(np.float32)
    out[~np.isfinite(comp)] = np.nan
    return np.ascontiguousarray(out)


# ALOS-2 PALSAR-2 gamma-nought ranges (dB) mapped to [0, 1]
PALSAR_DB_RANGE = {"HH": (-30.0, 0.0), "HV": (-35.0, -5.0)}
PALSAR_DEFAULT_YEAR = 2021  # latest annual mosaic on Planetary Computer


def fetch_alos_palsar(
    lat: float,
    lon: float,
    radius_m: float,
    output_size: Tuple[int, int],
    polarizations: Tuple[str, ...] = ("HH", "HV"),
    year: int = PALSAR_DEFAULT_YEAR,
) -> Optional[np.ndarray]:
    """
    Fetch L-band backscatter from the JAXA ALOS-2 PALSAR-2 annual global mosaic (25 m).

    Uses collection ``alos-palsar-mosaic`` on Microsoft Planetary Computer: one mosaic per
    year in 1-degree tiles, so a sample needs at most a few reads (no compositing). Digital
    numbers are converted to gamma-nought in dB (10 log10(DN^2) - 83). No-data and ocean are
    NaN. Same box and orientation (row 0 = south) as the other sources.

    Returns (H, W, len(polarizations)) float32 in [0, 1] (fixed ranges in ``PALSAR_DB_RANGE``),
    or None if no mosaic covers the box.
    """
    import warnings
    try:
        import planetary_computer
        import pystac_client
        from rasterio.enums import Resampling
    except ImportError as e:  # pragma: no cover - dependency guard
        warnings.warn(f"ALOS PALSAR needs pystac-client, planetary-computer and rasterio: {e}")
        return None

    bbox, transform = _pc_grid(lat, lon, radius_m, output_size)
    try:
        catalog = pystac_client.Client.open(PC_STAC_URL, modifier=planetary_computer.sign_inplace)
        items = list(catalog.search(collections=["alos-palsar-mosaic"], bbox=bbox,
                                    datetime=f"{year}-01-01/{year}-12-31").items())
    except Exception as e:
        warnings.warn(f"ALOS PALSAR search failed: {e}")
        return None
    items = [it for it in items if all(p in it.assets for p in polarizations + ("mask",))]
    if not items:
        return None

    out = np.full(tuple(output_size) + (len(polarizations),), np.nan, np.float32)
    for item in items:  # 1-degree tiles; a box near a tile edge needs more than one
        mask = _read_onto_grid(item.assets["mask"].href, transform, output_size, Resampling.nearest, nodata=0)
        valid = np.isfinite(mask) & (mask != 50)  # 50 = ocean
        for i, p in enumerate(polarizations):
            dn = _read_onto_grid(item.assets[p].href, transform, output_size, Resampling.bilinear, nodata=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                db = 10.0 * np.log10(dn ** 2) - 83.0
            ok = valid & np.isfinite(db) & np.isnan(out[..., i])
            lo, hi = PALSAR_DB_RANGE[p]
            out[..., i][ok] = np.clip((db[ok] - lo) / (hi - lo), 0.0, 1.0)
    if not np.isfinite(out).any():
        return None
    return np.ascontiguousarray(np.flip(out, axis=0))  # row 0 = south


if __name__ == "__main__":
    # Test Sentinel-2 fetch
    print("Testing Sentinel-2 fetch...")
    
    # Test location: Swiss Alps
    lat, lon = 46.5, 8.0
    radius_m = 2000
    output_size = (128, 128)
    
    img = fetch_sentinel2(lat, lon, radius_m, output_size)
    if img is not None:
        print(f"  Sentinel-2: shape={img.shape}, range=[{img.min():.2f}, {img.max():.2f}]")
    else:
        print("  Sentinel-2 fetch failed")
    
    # Test SAR synthesis
    print("\nTesting SAR synthesis...")
    dem = np.random.randn(256, 256) * 500 + 2000  # Fake DEM
    sar = fetch_sentinel1_proxy(dem, output_size)
    print(f"  Synthetic SAR: shape={sar.shape}, range=[{sar.min():.2f}, {sar.max():.2f}]")

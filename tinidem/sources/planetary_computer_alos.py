"""
Microsoft Planetary Computer ALOS World 3D 30m (AW3D30) DEM source.

Uses the Planetary Computer STAC API for fast access to ALOS DEM tiles.
No API key required for reading data.

Documentation: https://planetarycomputer.microsoft.com/dataset/alos-dem
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    import planetary_computer
    import pystac_client
    import rasterio
    from rasterio.merge import merge
    HAS_PLANETARY_COMPUTER = True
except ImportError:
    HAS_PLANETARY_COMPUTER = False


# Planetary Computer STAC API endpoint
PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def _check_dependencies() -> bool:
    """Check if required dependencies are installed."""
    if not HAS_PLANETARY_COMPUTER:
        print("   ⚠️ planetary-computer package not installed")
        print("   Install with: pip install planetary-computer pystac-client")
        return False
    return True


def fetch_alos_dem_pc(
    bounds: Tuple[float, float, float, float],
    target_shape: Optional[Tuple[int, int]] = None,
) -> Optional[np.ndarray]:
    """
    Fetch ALOS DEM (AW3D30) from Microsoft Planetary Computer.
    
    Args:
        bounds: (south, west, north, east) in degrees
        target_shape: Optional (height, width) to resample to
        
    Returns:
        Elevation array in meters, or None if not available
    """
    if not _check_dependencies():
        return None
    
    south, west, north, east = bounds
    
    # Check coverage (ALOS DEM covers roughly -60 to 60 latitude)
    if south > 60 or north < -60:
        print("   ⚠️ ALOS DEM: Region outside coverage (lat -60 to 60)")
        return None
    
    try:
        # Connect to Planetary Computer STAC API
        catalog = pystac_client.Client.open(
            PC_STAC_URL,
            modifier=planetary_computer.sign_inplace,
        )
        
        # Search for ALOS DEM tiles covering our bounds
        # bbox format for STAC: [west, south, east, north]
        bbox = [west, south, east, north]
        
        search = catalog.search(
            collections=["alos-dem"],
            bbox=bbox,
        )
        
        items = list(search.items())
        
        if not items:
            print("   ⚠️ ALOS DEM (PC): No tiles found for this region")
            return None
        
        print(f"   ALOS DEM (PC): Found {len(items)} tiles")
        
        # Read and merge tiles
        datasets = []
        for item in items:
            # Get the elevation data asset
            if "data" in item.assets:
                asset = item.assets["data"]
            elif "elevation" in item.assets:
                asset = item.assets["elevation"]
            else:
                # Find any tif asset
                tif_assets = [k for k, v in item.assets.items() 
                              if v.href.endswith('.tif')]
                if tif_assets:
                    asset = item.assets[tif_assets[0]]
                else:
                    continue
            
            try:
                ds = rasterio.open(asset.href)
                datasets.append(ds)
            except Exception as e:
                print(f"   ⚠️ Failed to open tile: {e}")
                continue
        
        if not datasets:
            print("   ⚠️ ALOS DEM (PC): Could not open any tiles")
            return None
        
        # Merge tiles with bounds clipping
        if len(datasets) == 1:
            # Single tile - read with window
            from rasterio.windows import from_bounds
            src = datasets[0]
            window = from_bounds(west, south, east, north, src.transform)
            # boundless + fill: pixels outside the tile become nodata, not 0 m
            data = src.read(1, window=window, boundless=True, fill_value=-9999)
            src.close()
        else:
            # Multiple tiles - merge with bounds
            # nodata=-9999: pixels not covered by any tile become nodata, not 0 m
            data, transform = merge(datasets, bounds=(west, south, east, north), nodata=-9999)
            
            for ds in datasets:
                ds.close()
            
            if data.ndim == 3:
                data = data[0]
        
        # Validate data
        if data.size == 0 or data.shape[0] == 0 or data.shape[1] == 0:
            print(f"   ⚠️ ALOS DEM (PC): Empty data (shape={data.shape})")
            return None
        
        # Convert to float and handle nodata
        data = data.astype(np.float32)
        data[data == -9999] = np.nan
        data[data < -500] = np.nan  # Invalid elevation values

        # Fill thin gaps (e.g. a strip at the box edge just outside the returned tiles)
        # from the nearest valid pixel; large voids stay NaN.
        gaps = np.isnan(data)
        if gaps.any() and gaps.mean() < 0.05 and (~gaps).any():
            from scipy.ndimage import distance_transform_edt
            dist, (iy, ix) = distance_transform_edt(gaps, return_indices=True)
            fill = gaps & (dist <= 3)
            data[fill] = data[iy[fill], ix[fill]]
        
        # Ensure correct orientation (north at top)
        # Planetary Computer data may have inverted y-axis
        data = np.flipud(data)
        
        # Resample if target shape specified
        if target_shape is not None and data.shape != target_shape:
            from scipy.ndimage import zoom
            zoom_factors = (target_shape[0] / data.shape[0], target_shape[1] / data.shape[1])
            data = zoom(data, zoom_factors, order=1)
        
        print(f"   ✅ ALOS DEM (PC) fetched: {data.shape}")
        return data
        
    except Exception as e:
        print(f"   ❌ ALOS DEM (PC) failed: {e}")
        return None

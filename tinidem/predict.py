"""Run TiniDEM for a point (one 3.84 km tile) or an area (a mosaic of overlapping tiles).

Output: a GeoTIFF of bare-earth terrain heights (m) on a 7.5 m grid in geographic coordinates
(EPSG:4326). Heights are not converted to a specific vertical datum; they approximate heights
above the geoid (mean sea level), like the input DSMs.
"""
import math
from pathlib import Path

import numpy as np
import torch

from .inputs import HALF_SIZE_M, M_PER_DEG, fetch_tile, model_input, tile_bounds
from .model import load_model

DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "tinidem.pt"


def pick_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_tile(model, cfg, device, lat, lon, use_imagery=True, log=print, on_inputs=None):
    """Terrain heights (m), (512, 512), NORTH-up, for the tile centred on (lat, lon).

    Optional on_inputs(record) receives the prepared, south-up input arrays for each successful
    tile: DSMs in metres, imagery in [0, 1], source availability flags, coordinates and config.
    Gaps are filled exactly as for inference; unavailable source arrays contain zeros.
    """
    dsm, imagery, missing = fetch_tile(lat, lon, cfg, use_imagery=use_imagery, log=log)
    if missing:
        log(f"    missing sources: {', '.join(missing)}")
    dem_in, img_in, bicubic, dem_available, img_available = model_input(dsm, imagery, cfg)
    out = model(torch.from_numpy(dem_in)[None].to(device), torch.from_numpy(img_in)[None].to(device))
    r_lo, r_hi = cfg["residual_range"]
    e_lo, e_hi = cfg["elevation_range"]
    z = bicubic * (e_hi - e_lo) + e_lo + out[0, 0].float().cpu().numpy() * (r_hi - r_lo) + r_lo
    if on_inputs is not None:
        prepared_dsms = dem_in[:len(dem_available)] * (e_hi - e_lo) + e_lo
        prepared_dsms[~dem_available] = 0
        on_inputs(dict(lat=lat, lon=lon, cfg=cfg, dsms=prepared_dsms,
                       imagery=img_in[:imagery.shape[0]].copy(),
                       dem_available=dem_available, img_available=img_available))
    return np.flipud(z).astype(np.float32)  # model space is south-up


def _write(path, z, west, south, east, north):
    import rasterio
    from rasterio.transform import from_bounds
    h, w = z.shape
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_bounds(west, south, east, north, w, h), nodata=np.nan,
                       compress="deflate", predictor=3, tiled=True) as dst:
        dst.write(z, 1)
        dst.update_tags(1, units="m", description="TiniDEM bare-earth terrain height")


def run_point(lat, lon, out, weights=DEFAULT_WEIGHTS, device=None, use_imagery=True, log=print,
              on_inputs=None):
    """One 3.84 x 3.84 km tile centred on (lat, lon); see predict_tile for on_inputs."""
    device = pick_device(device)
    model, cfg = load_model(weights, device)
    log(f"tile at ({lat:.5f}, {lon:.5f})")
    z = predict_tile(model, cfg, device, lat, lon, use_imagery, log, on_inputs=on_inputs)
    s, w, n, e = tile_bounds(lat, lon)
    _write(out, z, w, s, e, n)
    log(f"written {out}")


def run_area(south, west, north, east, out, weights=DEFAULT_WEIGHTS, device=None, use_imagery=True,
             overlap_m=480.0, max_tiles=400, log=print, on_inputs=None):
    """Mosaic of overlapping tiles, blended with linear weights; see predict_tile for on_inputs."""
    import rasterio.warp
    from rasterio.transform import from_bounds

    device = pick_device(device)
    model, cfg = load_model(weights, device)
    res = cfg["output_resolution_m"]
    lat0 = (south + north) / 2
    dlat, dlon = res / M_PER_DEG, res / (M_PER_DEG * math.cos(math.radians(lat0)))
    H, W = max(1, round((north - south) / dlat)), max(1, round((east - west) / dlon))
    dst_tf = from_bounds(west, south, east, north, W, H)

    # tile centres on a regular grid; neighbouring tiles overlap by overlap_m
    step = 2 * HALF_SIZE_M - overlap_m
    ny = max(1, math.ceil(((north - south) * M_PER_DEG - overlap_m) / step))
    nx = max(1, math.ceil(((east - west) * M_PER_DEG * math.cos(math.radians(lat0)) - overlap_m) / step))
    if nx * ny > max_tiles:
        raise SystemExit(f"{nx * ny} tiles needed (more than --max-tiles {max_tiles}); choose a smaller area")
    lats = [south + (HALF_SIZE_M + i * step) / M_PER_DEG for i in range(ny)]
    log(f"area {H} x {W} px, {nx * ny} tiles")

    # blending weight: 0 at the tile edge, 1 from overlap_m/2 inwards (the outer pixels are least reliable)
    n_px = 512
    ramp = np.clip((np.minimum(np.arange(n_px), np.arange(n_px)[::-1]) + 0.5) / max(1.0, overlap_m / 2 / res), 0, 1)
    wt = np.outer(ramp, ramp).astype(np.float32)

    acc, wsum = np.zeros((H, W), np.float64), np.zeros((H, W), np.float64)
    k = 0
    for la in lats:
        cos = math.cos(math.radians(la))
        for j in range(nx):
            lo = west + (HALF_SIZE_M + j * step) / (M_PER_DEG * cos)
            k += 1
            log(f"tile {k}/{nx * ny} at ({la:.5f}, {lo:.5f})")
            try:
                z = predict_tile(model, cfg, device, la, lo, use_imagery, log, on_inputs=on_inputs)
            except Exception as e:
                log(f"    skipped: {e}")
                continue
            s, w, n, e = tile_bounds(la, lo)
            src_tf = from_bounds(w, s, e, n, n_px, n_px)
            for arr, target in ((z * wt, acc), (wt, wsum)):
                tmp = np.zeros((H, W), np.float32)
                rasterio.warp.reproject(arr.astype(np.float32), tmp, src_transform=src_tf, src_crs="EPSG:4326",
                                        dst_transform=dst_tf, dst_crs="EPSG:4326",
                                        resampling=rasterio.warp.Resampling.bilinear, src_nodata=None, dst_nodata=0)
                target += tmp
    z = np.where(wsum > 1e-6, acc / np.maximum(wsum, 1e-6), np.nan).astype(np.float32)
    _write(out, z, west, south, east, north)
    log(f"written {out}")

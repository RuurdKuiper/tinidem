"""Download the inputs for one 3.84 x 3.84 km tile and turn them into model input.

A tile is the latitude-longitude box of +-1920 m around its centre (111 320 m per degree of latitude,
111 320 cos(lat) m per degree of longitude). Arrays are south-up (row 0 = south), as in training.

    DSMs (30 m, 128 x 128):   Copernicus GLO-30 (AWS), AW3D30 and NASADEM (Microsoft Planetary Computer)
    Imagery (7.5 m, 512 x 512): Esri World Imagery RGB, Sentinel-2 RGB, Sentinel-2 NIR/SWIR,
                                ALOS-2 PALSAR-2 HH/HV (all free; no account needed)

A source that cannot be downloaded is passed to the model as missing; the model was trained
with random removal of sources and works with any subset (at least one DSM).
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import zoom

HALF_SIZE_M = 1920.0
DSM_SIZE = 128
IMAGERY_SIZE = 512
M_PER_DEG = 111320.0


def set_tile_size(half_m):
    """Use tiles of 2 * half_m metres instead of the 3.84 km training tiles.

    The network is fully convolutional, so larger tiles (e.g. 7.68 km, 256 -> 1024 pixels) give the same
    result away from the tile edges, with fewer edges to blend."""
    global HALF_SIZE_M, DSM_SIZE, IMAGERY_SIZE
    n = int(round(2 * half_m / 30.0))
    HALF_SIZE_M, DSM_SIZE, IMAGERY_SIZE = float(half_m), n, 4 * n


def tile_bounds(lat, lon, half=None):
    """(south, west, north, east) in degrees of the tile centred on (lat, lon)."""
    half = HALF_SIZE_M if half is None else half
    dlat = half / M_PER_DEG
    dlon = half / (M_PER_DEG * np.cos(np.radians(lat)))
    return lat - dlat, lon - dlon, lat + dlat, lon + dlon


def _resample(a, size):
    """Resample to size x size (bilinear), keeping gaps as NaN."""
    if a.shape == (size, size):
        return a
    f = (size / a.shape[0], size / a.shape[1])
    gap = np.isnan(a)
    if gap.any():
        out = zoom(np.where(gap, np.nanmean(a), a), f, order=1)
        out[zoom(gap.astype(float), f, order=0) > 0.5] = np.nan
        return out
    return zoom(a, f, order=1)


def fetch_dsm(name, lat, lon):
    """One DSM in metres, (128, 128), south-up; None if unavailable."""
    s, w, n, e = tile_bounds(lat, lon)
    bounds, shape = (s, w, n, e), (DSM_SIZE, DSM_SIZE)
    if name == "COP30":
        from .sources.aws_copernicus import AWSCopernicusSource
        data = AWSCopernicusSource(dem_type="COP30").fetch(lat, lon, HALF_SIZE_M).oriented(north_up=False)
    elif name == "AW3D30":
        from .sources.planetary_computer_alos import fetch_alos_dem_pc
        data = fetch_alos_dem_pc(bounds, shape)
        if data is None:  # fallback: JAXA direct download
            from .sources.jaxa_aw3d30 import fetch_aw3d30
            data = fetch_aw3d30(bounds, shape)
    elif name == "NASADEM":
        from .sources.planetary_computer_nasadem import fetch_nasadem_pc
        data = fetch_nasadem_pc(bounds, shape)
    else:
        raise ValueError(name)
    return None if data is None else _resample(np.asarray(data, np.float32), DSM_SIZE)


def fetch_imagery(name, lat, lon):
    """One imagery product, (C, 512, 512) in [0, 1], south-up; None if unavailable."""
    shape = (IMAGERY_SIZE, IMAGERY_SIZE)
    if name == "esri_rgb":
        from .sources.satellite_imagery import fetch_satellite_imagery
        img = fetch_satellite_imagery(lat, lon, HALF_SIZE_M, height_map_shape=shape, source="esri")
        return None if img is None else img[:, :, :3].transpose(2, 0, 1).astype(np.float32) / 255.0
    if name == "sentinel2_rgb":
        from .sources.sentinel import fetch_sentinel2_rgb
        img = fetch_sentinel2_rgb(lat, lon, HALF_SIZE_M, output_size=shape)
        if img is None:
            return None
        img = img.transpose(2, 0, 1).astype(np.float32)
        return img / 255.0 if np.nanmax(img) > 1.0 else img
    if name == "sentinel2_nirswir":
        from .sources.sentinel import fetch_sentinel2_nirswir
        img = fetch_sentinel2_nirswir(lat, lon, HALF_SIZE_M, shape)
    elif name == "alos_palsar":
        from .sources.sentinel import fetch_alos_palsar
        img = fetch_alos_palsar(lat, lon, HALF_SIZE_M, shape)
    else:
        raise ValueError(name)
    return None if img is None else img.transpose(2, 0, 1).astype(np.float32)


def fetch_tile(lat, lon, cfg, use_imagery=True, workers=7, log=print):
    """Download all sources of one tile in parallel.

    Returns dsms (3, 128, 128) in metres and imagery (C, 512, 512) in [0, 1], NaN where missing."""
    dsm_names, img_names = cfg["dem_sources"], cfg["imagery_sources"]
    counts = [cfg["imagery_channel_counts"][s] for s in img_names]

    def safe(fn, name):
        try:
            return fn(name, lat, lon)
        except Exception as e:  # unavailable source: treated as missing
            log(f"    {name}: unavailable ({str(e)[:80]})")
            return None

    with ThreadPoolExecutor(workers) as pool:
        dsm_f = [pool.submit(safe, fetch_dsm, n) for n in dsm_names]
        img_f = [pool.submit(safe, fetch_imagery, n) if use_imagery else None for n in img_names]
        dsms = [f.result() for f in dsm_f]
        imgs = [f.result() if f is not None else None for f in img_f]

    dsm = np.stack([d if d is not None and d.shape == (DSM_SIZE, DSM_SIZE)
                    else np.full((DSM_SIZE, DSM_SIZE), np.nan, np.float32) for d in dsms])
    blocks = []
    for img, n in zip(imgs, counts):
        if img is None or img.shape != (n, IMAGERY_SIZE, IMAGERY_SIZE):
            img = np.full((n, IMAGERY_SIZE, IMAGERY_SIZE), np.nan, np.float32)
        blocks.append(img)
    imagery = np.concatenate(blocks).astype(np.float16).astype(np.float32)  # stored as float16 in training
    missing = [n for n, d in zip(dsm_names, dsms) if d is None] + \
              [n for n, i in zip(img_names, imgs) if i is None]
    return dsm, imagery, missing


def model_input(dsm_m, imagery, cfg):
    """Model input exactly as in training (sr_dem SRDataset, source mode).

    dsm_m: (3, 128, 128) DSMs in metres; imagery: (C, 512, 512) in [0, 1]; NaN = missing.
    Returns dem (6, 128, 128), imagery (C + 4, 512, 512), bicubic baseline (512, 512) normalised,
    and the availability of each source."""
    lo, hi = cfg["elevation_range"]
    dems = np.clip((dsm_m - lo) / (hi - lo), 0, 1).astype(np.float32)
    counts = [cfg["imagery_channel_counts"][s] for s in cfg["imagery_sources"]]
    bounds = np.cumsum([0] + counts)
    min_valid = cfg.get("min_valid_fraction", 0.5)

    def available(block):
        return block.size > 0 and np.isfinite(block).mean() >= min_valid

    dem_avail = np.array([available(dems[i]) for i in range(len(dems))])
    img_avail = np.array([available(imagery[a:b]) for a, b in zip(bounds[:-1], bounds[1:])], dtype=bool)
    if not dem_avail.any():
        raise ValueError("no DSM available for this tile")

    def fill(block, keep):
        if not keep:
            return np.zeros_like(block)
        out = block.copy()
        for c in range(out.shape[0]):
            bad = ~np.isfinite(out[c])
            if bad.any():
                out[c][bad] = np.nanmean(out[c]) if (~bad).any() else 0.0
        return out

    # gaps in one DSM are first filled from the other available DSMs at the same pixel
    if dem_avail.sum() > 1:
        with np.errstate(all="ignore"):
            others = np.nanmean(np.where(dem_avail[:, None, None], dems, np.nan), axis=0)
        dems = dems.copy()
        for i in np.flatnonzero(dem_avail):
            gap = ~np.isfinite(dems[i]) & np.isfinite(others)
            dems[i][gap] = others[gap]
    dems = np.concatenate([fill(dems[i:i + 1], dem_avail[i]) for i in range(len(dems))])
    imagery = np.concatenate([fill(imagery[a:b], img_avail[j])
                              for j, (a, b) in enumerate(zip(bounds[:-1], bounds[1:]))])

    out_size = imagery.shape[1]
    # pixel edges aligned (pixels are areas); the default zoom (used in training) stretches the grid towards
    # the tile edges, which the network cannot correct, so the aligned base is more accurate
    bicubic = zoom(dems[dem_avail].mean(axis=0).astype(np.float64), out_size // dems.shape[1], order=3,
                   grid_mode=True, mode="reflect").astype(np.float32)
    dem_in = np.concatenate([dems, np.broadcast_to(dem_avail.astype(np.float32)[:, None, None], dems.shape)])
    img_flags = np.broadcast_to(img_avail.astype(np.float32)[:, None, None], (len(counts), out_size, out_size))
    img_in = np.concatenate([imagery, img_flags])
    return dem_in, img_in, bicubic, dem_avail, img_avail

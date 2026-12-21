# TiniDEM

TiniDEM produces a bare-earth terrain model on a 7.5 m grid for any place on Earth from free global data.
It fuses three 30 m surface models (Copernicus GLO-30, AW3D30, NASADEM) with optical and radar imagery
(Esri World Imagery, Sentinel-2 RGB, Sentinel-2 NIR/SWIR, ALOS-2 PALSAR-2) in a small neural network
(0.24 M parameters). All inputs are downloaded automatically; no account or API key is needed.

This repository contains the inference pipeline and the trained model of the paper:

> Kuiper, R.J.A. (2026). TiniDEM: fusing free global elevation models with optical and radar imagery into a
> robust bare-earth terrain model on a 7.5 m grid. Manuscript submitted for
> publication.

A global map made with the model can be viewed at <https://tinitopo.com>.

## Try it in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RuurdKuiper/tinidem/blob/main/tinidem_colab.ipynb)

Open `tinidem_colab.ipynb` in Colab, enter a latitude and longitude, and download the terrain model as a GeoTIFF.
The notebook also shows every elevation and imagery input used, with unavailable sources labelled.
For an area, select a tile to inspect its inputs. These are the prepared model inputs, including gap filling;
imagery bands are displayed on the model's [0, 1] scale. An optional final cell shows an interactive
3D terrain view with adjustable vertical exaggeration. Nothing needs to be installed locally.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or newer. Runs on a CPU; a GPU (CUDA or Apple silicon) is used automatically if available.

## Use

One 3.84 × 3.84 km tile centred on a point (latitude, longitude):

```bash
python -m tinidem point 46.5775 7.9819 -o eiger.tif
```

An area (south, west, north, east), as a mosaic of overlapping tiles:

```bash
python -m tinidem area 47.01 8.39 47.07 8.48 -o area.tif
```

Options: `--no-imagery` (DSMs only), `--device cpu|cuda|mps`, `--overlap-m` (overlap between tiles, default 480 m),
`--max-tiles` (safety limit, default 400). Downloaded tiles are cached in `./cache` (set `TINIDEM_CACHE` to change this).
A tile takes a few seconds; most of the time is spent downloading.

From Python:

```python
from tinidem.predict import run_point, run_area
run_point(46.5775, 7.9819, "eiger.tif")
```

## Output

A GeoTIFF of terrain heights in metres, float32, in geographic coordinates (EPSG:4326) with pixels of 7.5 m
on the ground. Heights are not converted to a specific vertical datum: like the input DSMs, they approximate
heights above the geoid (mean sea level).

If a source cannot be downloaded at a location (for example NASADEM north of 60° N, or cloudy optical imagery),
the model runs without it; it was trained with random removal of whole sources and accepts any subset with
at least one DSM. Missing sources are reported while running.

## How it works

For each tile, the three DSMs are read on a 128 × 128 grid at 30 m and the imagery on a 512 × 512 grid at
7.5 m. The network predicts a correction to bicubic upsampling of the mean of the DSMs: it removes vegetation
and buildings and adds terrain detail. See the paper for the training data (national lidar and photogrammetric
terrain models of Switzerland, Italy and the USA), evaluation and limitations.

| File | Content |
|---|---|
| `tinidem/predict.py` | point and area prediction, mosaicking, GeoTIFF output |
| `tinidem/inputs.py` | downloading the inputs of a tile and preparing the model input |
| `tinidem/model.py` | the network |
| `tinidem/sources/` | downloaders for the DSMs and imagery |
| `weights/tinidem.pt` | the trained model of the paper |

## Data sources

Copernicus GLO-30 (© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under
COPERNICUS by the European Union and ESA), AW3D30 (© JAXA), NASADEM (NASA JPL), Sentinel-2 (contains modified
Copernicus Sentinel data), Sentinel-2 cloudless 2021 (© EOX IT Services GmbH, CC BY-NC-SA 4.0;
<https://s2maps.eu>), ALOS-2 PALSAR-2 annual mosaics (© JAXA), Esri World Imagery (Esri, Maxar, Earthstar
Geographics and the GIS user community). AW3D30, NASADEM, Sentinel-2 and PALSAR-2 are read from the Microsoft
Planetary Computer, Copernicus GLO-30 from the AWS Open Data registry. Please respect the terms of use of each
source.

## License

The code is released under the MIT License (see `LICENSE`). The model weights (`weights/tinidem.pt`) are
released under CC BY-NC-SA 4.0 (see `weights/LICENSE`), because the model was trained with the Sentinel-2 cloudless
mosaic, which is licensed CC BY-NC-SA 4.0. Terrain models produced with the weights fall under the same terms.
The input data downloaded by the pipeline remain subject to the terms of their providers (see Data sources).

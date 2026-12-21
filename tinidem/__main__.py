"""Command line:

    python -m tinidem point LAT LON [-o out.tif]
    python -m tinidem area SOUTH WEST NORTH EAST [-o out.tif]
"""
import argparse

from .predict import DEFAULT_WEIGHTS, run_area, run_point


def main():
    ap = argparse.ArgumentParser(prog="python -m tinidem", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("point", help="one 3.84 x 3.84 km tile centred on a point")
    p.add_argument("lat", type=float)
    p.add_argument("lon", type=float)
    a = sub.add_parser("area", help="a latitude-longitude box, as a mosaic of overlapping tiles")
    for k in ("south", "west", "north", "east"):
        a.add_argument(k, type=float)
    a.add_argument("--overlap-m", type=float, default=480.0, help="overlap between neighbouring tiles")
    a.add_argument("--max-tiles", type=int, default=400, help="safety limit on the number of tiles")
    for q in (p, a):
        q.add_argument("-o", "--out", default="tinidem.tif", help="output GeoTIFF (default: tinidem.tif)")
        q.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
        q.add_argument("--device", default=None, help="cpu, cuda or mps (default: best available)")
        q.add_argument("--no-imagery", action="store_true", help="use the DSMs only")
    args = ap.parse_args()
    common = dict(weights=args.weights, device=args.device, use_imagery=not args.no_imagery)
    if args.cmd == "point":
        run_point(args.lat, args.lon, args.out, **common)
    else:
        run_area(args.south, args.west, args.north, args.east, args.out, overlap_m=args.overlap_m,
                 max_tiles=args.max_tiles, **common)


if __name__ == "__main__":
    main()

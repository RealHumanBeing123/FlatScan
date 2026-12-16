"""Command line:  python -m flatscan.cli photo1.jpg photo2.jpg -o scan.pdf --mode color --no-ocr"""
import argparse
import glob
import os
import sys

from . import pipeline


def main(argv=None):
    ap = argparse.ArgumentParser(prog="flatscan", description="Turn photos of paper into a clean PDF.")
    ap.add_argument("photos", nargs="+")
    ap.add_argument("-o", "--output", default="scan.pdf")
    ap.add_argument("--mode", default="color", choices=["color", "gray", "bw", "original"])
    ap.add_argument("--no-ocr", action="store_true", help="skip text recognition (faster, PDF is not searchable)")
    ap.add_argument("--straighten", action="store_true", help="also level slightly crooked text lines (cosmetic)")
    ap.add_argument("--no-turn", action="store_true", help="do not turn sideways/upside-down pages")
    ap.add_argument("--paper", default="auto", help="auto, A4, Letter, Legal, A5")
    a = ap.parse_args(argv)
    files = []
    for p in a.photos:
        files += sorted(glob.glob(p)) or [p]
    opt = pipeline.Options(a.mode, a.straighten, not a.no_turn, not a.no_ocr, a.paper)
    pages = []
    for f in files:
        if not os.path.exists(f):
            print("Not found:", f, file=sys.stderr)
            return 2
        p = pipeline.scan(pipeline.load_photo(f), opt)
        print(f"{os.path.basename(f)}: page {'found' if p.confidence > 0 else 'NOT found (whole photo used)'}, "
              f"{len(p.boxes)} text lines", flush=True)
        pages.append(p)
    pipeline.save_pdf(pages, a.output)
    print("Saved", a.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())

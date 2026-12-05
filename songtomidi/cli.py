"""Command-line interface: python -m songtomidi.cli song.mp3 [--quality high] [--out DIR]"""
import argparse
import sys

from .paths import default_output_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description="Convert songs to multi-part MIDI")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--quality", default="high", choices=["standard", "high", "maximum"])
    ap.add_argument("--tempo", default="auto", choices=["auto", "constant", "follow"])
    ap.add_argument("--out", default=str(default_output_dir()))
    a = ap.parse_args(argv)
    from .pipeline import process
    last = [-1]

    def progress(f):
        pct = int(f * 100)
        if pct != last[0]:
            last[0] = pct
            print(f"\r[{pct:3d}%]", end="", file=sys.stderr, flush=True)

    def log(m):
        print("\r" + m, flush=True)

    for f in a.files:
        process(f, a.out, a.quality, a.tempo, progress, log)


if __name__ == "__main__":
    main()

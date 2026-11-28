"""Convert MovieLens 100K and 1M to the TSV files read by the split preparation.

Reads the GroupLens archives from ``datasets/raw/`` (``ml-100k.zip``, ``ml-1m.zip``; downloaded
when missing) and writes ``datasets/movielens_100k.tsv`` and ``datasets/movielens_1m.tsv`` with
the columns ``user_id``, ``item_id``, ``rating`` and ``timestamp``, rows in the order of the source
file. The sha256 of each output is checked against the file used in the thesis, which the split
manifests record as ``source_sha256``.

    python -m scripts.data.prepare_movielens [--datasets movielens_100k movielens_1m]
"""

import argparse
import hashlib
import io
from pathlib import Path
import urllib.request
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
SOURCES = {
    "movielens_100k": dict(url="https://files.grouplens.org/datasets/movielens/ml-100k.zip",
                           member="ml-100k/u.data", sep="\t", rating=int,
                           sha256="ecb4025ec09d52830e65854de08fd07a79ff7bb9201f7067d753c2f0516e5674"),
    "movielens_1m": dict(url="https://files.grouplens.org/datasets/movielens/ml-1m.zip",
                         member="ml-1m/ratings.dat", sep="::", rating=float,
                         sha256="e34e81987428ed9c8b375a1ff3b74bc764ba1943872e8c6f7fc64c77972ed770"),
}


def convert(name):
    spec = SOURCES[name]
    archive = DATASETS / "raw" / Path(spec["url"]).name
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", spec["url"], flush=True)
        urllib.request.urlretrieve(spec["url"], archive)
    with zipfile.ZipFile(archive) as z:
        text = z.read(spec["member"]).decode("latin-1")
    rows = [line.split(spec["sep"]) for line in text.splitlines() if line]
    frame = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])
    frame = frame.astype({"user_id": int, "item_id": int, "rating": spec["rating"], "timestamp": int})
    buffer = io.StringIO()
    frame.to_csv(buffer, sep="\t", index=False)
    data = buffer.getvalue().encode()
    digest = hashlib.sha256(data).hexdigest()
    if digest != spec["sha256"]:
        raise SystemExit(f"{name}: sha256 {digest} differs from the thesis file {spec['sha256']}")
    out = DATASETS / f"{name}.tsv"
    out.write_bytes(data)
    print(f"{out}: {len(frame)} ratings, sha256 {digest}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", choices=list(SOURCES), help="default: both")
    args = p.parse_args(argv)
    for name in args.datasets or SOURCES:
        convert(name)


if __name__ == "__main__":
    main()

"""Match public panel digests to a local Imagenette archive without extracting files."""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
import sys
import tarfile


ARCHIVE = "569b4497c98db6dd29f335d1f109cf315fe127053cedf69010d047f0188e158c"
PREFIX = {"A": "v17/122217/", "B": "v18/122218/", "C": "v20/122220/", "D": "v25/D/122929/"}
EXPECTED = {"A": 80, "B": 80, "C": 40, "D": 100}


def digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def locate(path):
    with Path(__file__).with_name("panels.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    panel_d = Path(__file__).resolve().parents[1] / "network/data/sample/images.csv"
    with panel_d.open(encoding="ascii", newline="") as f:
        rows.extend(csv.DictReader(f))
    pending = {(r["panel"], r["member_digest"]): r for r in rows}
    if len(pending) != len(rows) or Counter(r["panel"] for r in rows) != EXPECTED:
        raise ValueError("Unexpected panel manifest")
    found = {}
    with path.open("rb") as src:
        if digest(src) != ARCHIVE:
            raise ValueError("Expected the original imagenette2-320.tgz archive with SHA-256 " + ARCHIVE)
        src.seek(0)
        with tarfile.open(fileobj=src, mode="r|gz") as tar:
            for item in tar:
                if not item.isfile() or not item.name.lower().endswith(".jpeg"):
                    continue
                for panel, prefix in PREFIX.items():
                    key = panel, hashlib.sha256((prefix + item.name).encode("utf-8")).hexdigest()
                    if key not in pending:
                        continue
                    row = pending.pop(key)
                    with tar.extractfile(item) as data:
                        if digest(data) != row["file_digest"]:
                            raise ValueError("Image bytes differ from the panel manifest")
                    found[key] = item.name
    if pending or len(set(found.values())) != len(rows):
        raise ValueError("Expected a distinct archive member for every panel record")
    return [(r["panel"], r["model"], r["image"], found[r["panel"], r["member_digest"]])
            for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local path to imagenette2-320.tgz")
    parser.add_argument("--list", action="store_true", help="Print matched archive names as CSV")
    args = parser.parse_args()
    try:
        matches = locate(args.archive)
    except (OSError, ValueError, tarfile.TarError) as exc:
        parser.error(str(exc))
    if args.list:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(("panel", "model", "image", "member"))
        writer.writerows(matches)
    else:
        counts = Counter(m[0] for m in matches)
        print(f"PASS: {len(matches)} matched images. A={counts['A']} B={counts['B']} C={counts['C']} D={counts['D']}")


if __name__ == "__main__":
    main()

"""Prepare the first 128 official CIFAR-10 test examples for gradient replay."""

import argparse
import hashlib
import io
from pathlib import Path
import tarfile
from urllib.request import urlopen

import numpy as np


URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
OFFICIAL_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
ARCHIVE_SHA256 = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
ARCHIVE_BYTES = 170_052_171
MEMBER = "cifar-10-batches-bin/test_batch.bin"
COUNT = 128
ROW_BYTES = 1 + 3 * 32 * 32
DEST = Path(__file__).resolve().with_name("cifar10.npz")


def make_subset(source):
    archive = source.read(ARCHIVE_BYTES + 1)
    if len(archive) != ARCHIVE_BYTES or hashlib.md5(archive).hexdigest() != OFFICIAL_MD5:
        raise ValueError("Unexpected archive size or MD5. See the CIFAR-10 website.")
    if hashlib.sha256(archive).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Archive differs from the verified release")
    print("Archive SHA-256", ARCHIVE_SHA256)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as package:
        member = package.getmember(MEMBER)
        if not member.isfile() or member.size != 10_000 * ROW_BYTES:
            raise ValueError("Invalid test batch")
        with package.extractfile(member) as data:
            rows = np.frombuffer(data.read(COUNT * ROW_BYTES), dtype=np.uint8)
    rows = rows.reshape(COUNT, ROW_BYTES)
    images = rows[:, 1:].reshape(COUNT, 3, 32, 32).transpose(0, 2, 3, 1).copy()
    labels = rows[:, 0].astype("<i8")
    if labels.max() >= 10:
        raise ValueError("Invalid CIFAR-10 label")
    np.savez(DEST, images=images, labels=labels)
    with np.load(DEST, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["images"], images, strict=True)
        np.testing.assert_array_equal(saved["labels"], labels, strict=True)
    print("Subset SHA-256", hashlib.sha256(DEST.read_bytes()).hexdigest())
    print("Images", images.shape, images.dtype, hashlib.sha256(images.tobytes()).hexdigest())
    print("Labels", labels.shape, labels.dtype, hashlib.sha256(labels.tobytes()).hexdigest())
    print("Label counts", np.bincount(labels, minlength=10).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a local official binary .tar.gz")
    args = parser.parse_args()
    with (args.archive.open("rb") if args.archive else urlopen(URL, timeout=120)) as source:
        make_subset(source)

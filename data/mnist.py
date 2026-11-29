"""
data/mnist.py
=============
Downloads MNIST and parses the raw IDX ("ubyte") binary files ourselves.

IDX format (big-endian):
    bytes 0-3  : magic number. 0x00000803 = images (3 dims), 0x00000801 = labels (1 dim)
                 -> byte 2 is the data type (0x08 = unsigned byte), byte 3 = number of dims
    next 4*ndim: size of each dimension as a big-endian uint32
    rest       : the raw pixel / label bytes
"""

import gzip
import os
import struct
import urllib.request

import numpy as np

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
]

DEFAULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets", "mnist")


def download(root=DEFAULT_DIR):
    os.makedirs(root, exist_ok=True)
    for fname in FILES.values():
        path = os.path.join(root, fname)
        if os.path.exists(path):
            continue
        last_err = None
        print(f"Downloading {fname} ...")
        for mirror in MIRRORS:
            try:
                urllib.request.urlretrieve(mirror + fname, path)
                break
            except Exception as e:  # try the next mirror
                last_err = e
                print(f"  mirror failed ({mirror}): {e.__class__.__name__}, trying next")
                if os.path.exists(path):
                    os.remove(path)
        else:
            raise RuntimeError(f"Could not download {fname}: {last_err}")


def parse_idx(path):
    """Parse an IDX file (optionally gzipped) into a NumPy array."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        raw = f.read()
    zero1, zero2, dtype_code, ndim = struct.unpack(">BBBB", raw[:4])
    if zero1 != 0 or zero2 != 0 or dtype_code != 0x08:
        raise ValueError(f"{path}: not an unsigned-byte IDX file")
    dims = struct.unpack(">" + "I" * ndim, raw[4:4 + 4 * ndim])
    data = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim)
    if data.size != int(np.prod(dims)):
        raise ValueError(f"{path}: expected {np.prod(dims)} values, got {data.size}")
    return data.reshape(dims)


def load_mnist(root=DEFAULT_DIR, flatten=True, normalize=True):
    """Returns (X_train, y_train, X_test, y_test) as NumPy arrays.

    X: float64 in [0, 1], shape (N, 784) if flatten else (N, 28, 28)
    y: int64 labels 0-9
    """
    download(root)
    arrays = {k: parse_idx(os.path.join(root, v)) for k, v in FILES.items()}
    X_train, X_test = arrays["train_images"], arrays["test_images"]
    if flatten:
        X_train = X_train.reshape(len(X_train), -1)
        X_test = X_test.reshape(len(X_test), -1)
    X_train = X_train.astype(np.float64)
    X_test = X_test.astype(np.float64)
    if normalize:
        X_train /= 255.0
        X_test /= 255.0
    return (X_train, arrays["train_labels"].astype(np.int64),
            X_test, arrays["test_labels"].astype(np.int64))

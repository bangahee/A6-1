"""
data/mnist.py
=============
MNIST를 다운로드하고, 원본 IDX("ubyte") 바이너리 파일을 직접 파싱합니다.

IDX 형식 (빅 엔디언):
    0-3 바이트 : 매직 넘버. 0x00000803 = 이미지 (3차원), 0x00000801 = 레이블 (1차원)
                 -> 2번째 바이트는 데이터 타입 (0x08 = unsigned byte), 3번째 바이트는 차원 수
    다음 4*ndim : 각 차원의 크기 (빅 엔디언 uint32)
    나머지      : 픽셀 / 레이블의 원시 바이트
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
        print(f"{fname} 다운로드 중 ...")
        for mirror in MIRRORS:
            try:
                urllib.request.urlretrieve(mirror + fname, path)
                break
            except Exception as e:  # 다음 미러 시도
                last_err = e
                print(f"  미러 실패 ({mirror}): {e.__class__.__name__}, 다음 미러 시도")
                if os.path.exists(path):
                    os.remove(path)
        else:
            raise RuntimeError(f"{fname} 다운로드 실패: {last_err}")


def parse_idx(path):
    """IDX 파일(gzip 압축 가능)을 NumPy 배열로 파싱합니다."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        raw = f.read()
    zero1, zero2, dtype_code, ndim = struct.unpack(">BBBB", raw[:4])
    if zero1 != 0 or zero2 != 0 or dtype_code != 0x08:
        raise ValueError(f"{path}: unsigned byte 형식의 IDX 파일이 아닙니다")
    dims = struct.unpack(">" + "I" * ndim, raw[4:4 + 4 * ndim])
    data = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim)
    if data.size != int(np.prod(dims)):
        raise ValueError(f"{path}: 값 {np.prod(dims)}개를 예상했으나 {data.size}개를 읽었습니다")
    return data.reshape(dims)


def load_mnist(root=DEFAULT_DIR, flatten=True, normalize=True):
    """(X_train, y_train, X_test, y_test)를 NumPy 배열로 반환합니다.

    X: [0, 1] 범위의 float64, flatten이면 (N, 784), 아니면 (N, 28, 28)
    y: 0-9 int64 레이블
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

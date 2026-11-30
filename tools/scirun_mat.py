"""Read uncompressed, little-endian MAT v5 dense real double matrices."""

import struct
from pathlib import Path

import numpy as np


def _element(data, offset, limit):
    if offset + 8 > limit:
        raise ValueError('truncated MAT element tag')
    tag, size = struct.unpack_from('<II', data, offset)
    if tag >> 16:
        kind, size = tag & 0xffff, tag >> 16
        if size > 4:
            raise ValueError('invalid small MAT element')
        start, following = offset + 4, offset + 8
    else:
        kind, start = tag, offset + 8
        following = start + ((size + 7) // 8) * 8
    if start + size > limit or following > limit:
        raise ValueError('truncated MAT element')
    return kind, data[start:start + size], following


def read_dense_double(path):
    data = Path(path).read_bytes()
    if len(data) < 128 or data[126:128] != b'IM':
        raise ValueError('expected a little-endian MAT v5 file')
    result = {}
    offset = 128
    while offset < len(data):
        if offset + 4 <= len(data) and struct.unpack_from('<I', data, offset)[0] == 15:
            raise ValueError('compressed MAT elements are unsupported')
        kind, matrix, offset = _element(data, offset, len(data))
        if kind == 15:
            raise ValueError('compressed MAT elements are unsupported')
        if kind != 14:
            raise ValueError(f'unsupported MAT element type {kind}')
        parts = []
        pos = 0
        while pos < len(matrix):
            kind, value, pos = _element(matrix, pos, len(matrix))
            parts.append((kind, value))
        if len(parts) != 4 or [p[0] for p in parts] not in ([6, 5, 1, 9], [6, 5, 2, 9]):
            raise ValueError('unsupported MAT matrix elements; expected real double')
        flags, dims, name, values = (p[1] for p in parts)
        if len(flags) < 8 or (flags[0] & 0x3f) != 6 or flags[1] & 0x08:
            raise ValueError('only real double matrices are supported')
        if len(dims) != 8:
            raise ValueError('expected a two-dimensional double matrix')
        shape = struct.unpack('<2i', dims)
        if min(shape) < 0 or len(values) != shape[0] * shape[1] * 8:
            raise ValueError('invalid double matrix dimensions or data')
        result[name.decode('ascii').rstrip('\x00')] = np.frombuffer(values, dtype='<f8').reshape(shape, order='F').copy()
    return result

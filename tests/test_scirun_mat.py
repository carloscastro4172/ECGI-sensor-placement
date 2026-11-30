import numpy as np
import pytest
import scipy.io as sio

from tools.scirun_mat import read_dense_double


def test_reads_uncompressed_double_column_major(tmp_path):
    m = np.arange(6, dtype=float).reshape(2, 3) + 0.5
    p = tmp_path / 'a.mat'
    sio.savemat(p, {'scirunmatrix': m, 'x': m}, do_compression=False)
    out = read_dense_double(p)
    np.testing.assert_array_equal(out['scirunmatrix'], m)
    np.testing.assert_array_equal(out['x'], m)


def test_compressed_raises(tmp_path):
    p = tmp_path / 'compressed.mat'
    sio.savemat(p, {'x': np.ones((2, 3))}, do_compression=True)
    with pytest.raises(ValueError, match='compressed'):
        read_dense_double(p)


def test_non_double_raises(tmp_path):
    p = tmp_path / 'integer.mat'
    sio.savemat(p, {'x': np.ones((2, 3), dtype=np.int32)})
    with pytest.raises(ValueError, match='double'):
        read_dense_double(p)

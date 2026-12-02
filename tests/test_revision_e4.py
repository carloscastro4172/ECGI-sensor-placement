import os
from pathlib import Path

from tools.revision_e4_bem import electrode_indices, sphere_validation


def test_sphere_constant_162():
    result = sphere_validation(2)
    assert 5.2e-4 / 2 <= result['error_l0'] <= 5.2e-4 * 2


def test_electrodes_match_closed_mesh():
    _, distances = electrode_indices(Path(os.environ['UTAH2002_DIR']))
    assert len(distances) == 192
    assert distances.max() == 0

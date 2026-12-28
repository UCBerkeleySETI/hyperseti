"""Regression tests for the utility modules: injection, telescopes, preflag files, logging, packaging."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.coordinates import SkyCoord

from hyperseti.observation.barycentric import barycentric_factor
from hyperseti.observation.telescopes import telescope_id
from hyperseti.injection import inject_signals, make_background
from hyperseti.processing.preprocess import load_flag_file

REPO = Path(__file__).resolve().parent.parent


def test_inject_into_integer_data():
    bg = make_background(n_chan=1024, seed=1)
    bg.data = (bg.data * 50).astype('uint8')
    original = bg.data.copy()
    out = inject_signals(bg, {'channel': 100, 'snr': 50}, smear=False)
    assert out.data.dtype == np.float32
    assert np.array_equal(bg.data, original)
    added = out.data - original
    assert (added[:, 0, 100] > 0).all() and np.count_nonzero(added) == 16
    with pytest.raises(ValueError, match='in place'):
        inject_signals(bg, {'channel': 100, 'snr': 50}, inplace=True)


@pytest.mark.parametrize('value', ['6', ' 6 ', 6, 6.0, np.float64(6), np.int32(6), 'GBT'])
def test_telescope_id_forms(value):
    assert telescope_id(value) == 6


@pytest.mark.parametrize('value', [6.5, float('nan'), 'nowhere', ''])
def test_telescope_id_rejects(value):
    with pytest.raises(ValueError, match='Unknown telescope'):
        telescope_id(value)


def test_barycentric_correction_with_numeric_string_telescope():
    bg = make_background(n_chan=16, seed=0)
    bg.attrs['sky_coord'] = SkyCoord('17h12m40s', '+12d24m13s')
    factor = barycentric_factor(bg, telescope='6')
    assert factor is not None and factor == barycentric_factor(bg, telescope='GBT')


def test_flag_csv_with_byte_order_mark(tmp_path):
    path = tmp_path / 'bands.csv'
    path.write_bytes(b'\xef\xbb\xbff_lo,f_hi,name\n1,2,a\n')
    assert load_flag_file(path) == [{'f_lo': 1.0, 'f_hi': 2.0, 'name': 'a'}]


def test_star_import_without_cupy():
    code = ("import sys; sys.modules['cupy'] = None\n"
            "from hyperseti import *\n"
            "import hyperseti\n"
            "assert not hyperseti.HAS_CUPY and 'find_et' not in hyperseti.__all__\n"
            "assert 'find_et' in dir(hyperseti) and callable(load_config)\n")
    res = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_all_lists_gpu_names_with_cupy():
    import hyperseti
    assert ('find_et' in hyperseti.__all__) == hyperseti.HAS_CUPY


def test_logger_registry_views():
    from hyperseti import singletons
    from hyperseti.utils import log
    logger = log.get_logger('hyperseti.test_registry_views')
    assert 'hyperseti.test_registry_views' in log.logger_name_list
    assert any(lgr is logger for lgr in singletons.logger_list)


def test_no_package_file_is_ignored():
    """hatchling leaves ignored files out of the wheel, even tracked ones."""
    if not (REPO / '.git').exists():
        pytest.skip('needs a git checkout')
    tracked = subprocess.run(['git', 'ls-files', 'hyperseti'], cwd=REPO, capture_output=True, text=True).stdout
    ignored = subprocess.run(['git', 'check-ignore', '--no-index', '--stdin'], cwd=REPO, input=tracked,
                             capture_output=True, text=True).stdout
    assert ignored == ''

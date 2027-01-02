"""Tests for the hyperseti_check_config command-line tool."""
import io
import subprocess
import sys

import pytest
import yaml

from hyperseti.cli.check_config import Style, build_parser, check, render_config
from hyperseti.config import DEFAULT_CONFIG, merge_config


def _run(argv, color=False):
    ns = build_parser().parse_args(argv + ([] if color else ['--no-color']))
    out, err = io.StringIO(), io.StringIO()
    return check(ns, out, err), out.getvalue(), err.getvalue()


def test_check_config_default_is_valid_and_complete():
    status, out, err = _run([])
    assert status == 0 and err == ''
    assert 'VALID' in out and 'INVALID' not in out
    assert 'iterative_blanking' in out and 'method: mad' in out and 'observation:' in out
    assert '\033[' not in out                       # no colour codes when disabled
    # Nothing differs from the defaults
    assert '(0 values)' in out


def test_check_config_changed_only_and_overrides():
    status, out, _ = _run(['--preset', 'wideband', '--max-dd', '4', '--changed-only'])
    assert status == 0
    assert 'max_dd: 4.0' in out and 'boxcar_search:' in out and 'enabled: true' in out
    assert 'normalize:' not in out                  # unchanged values hidden
    assert '(2 values)' in out
    assert 'smearing corr, boxcar ×10)' in out     # the flow line shows the widths in the dedoppler step


def test_check_config_color_and_yaml():
    _, out, _ = _run([], color=False)
    status, colored, _ = _run(['--color'], color=True)
    assert status == 0 and '\033[' in colored
    status, plain, _ = _run(['--yaml'])
    assert yaml.safe_load(plain) == merge_config(DEFAULT_CONFIG)


def test_check_config_invalid_file(tmp_path):
    bad = tmp_path / 'bad.yaml'
    bad.write_text("preprocess:\n  normalize:\n    method: rms\ndedoppler:\n  bogus: 1\n")
    status, out, err = _run([str(bad)])
    assert status == 1 and out == ''
    assert 'INVALID' in err and 'normalize.method' in err and 'dedoppler.bogus' in err

    status, _, err = _run([str(tmp_path / 'missing.yaml')])
    assert status == 1 and 'INVALID' in err


def test_check_config_reports_deprecated_keys(tmp_path):
    old = tmp_path / 'old.yaml'
    old.write_text("preprocess:\n  noise: std\n  blk_sk: true\npipeline:\n  n_boxcar: 4\n")
    status, out, _ = _run([str(old)])
    assert status == 0
    assert 'deprecated' in out and 'normalize.method' in out and 'block_sk' in out
    assert 'noise_model' not in out           # one warning per key, naming the current key
    assert 'dedoppler.boxcar_search' in out


def test_style_disabled_is_identity():
    assert Style(False)('x', 'red') == 'x'
    assert Style(True)('x', 'red') == '\033[31mx\033[0m'
    text, n = render_config(merge_config(), Style(False))
    assert n == 0 and 'preprocess:' in text


def test_check_config_exit_status_via_module(tmp_path):
    bad = tmp_path / 'bad.yaml'
    bad.write_text("pipeline:\n  n_boxcar: 0\n")
    res = subprocess.run([sys.executable, '-m', 'hyperseti.cli.check_config', str(bad), '--no-color'],
                         capture_output=True, text=True)
    assert res.returncode == 1 and 'INVALID' in res.stderr


@pytest.mark.parametrize('conf, message', [
    ({'screening': 'gbt_setcore2'}, 'screening.rules'),
    ({'screening': {'rules': {'multibeam': {'min_beam': 3}}}}, 'min_beam'),
    ({'classification': 'satelites'}, 'classification.catalogs'),
    ({'observation': {'telescope': 'GBTT'}}, 'observation.telescope'),
    ({'preprocess': {'preflag': {'file': 'no_such_list'}}}, 'preprocess.preflag'),
])
def test_check_config_files(conf, message, tmp_path, capsys):
    import yaml
    from hyperseti.cli.check_config import cmd_tool as check_config_tool
    from hyperseti.config import check_config_files

    cfg = merge_config(conf)
    with pytest.raises(ValueError, match=message):
        check_config_files(cfg)
    path = tmp_path / 'bad.yaml'
    path.write_text(yaml.safe_dump(conf))
    with pytest.raises(SystemExit) as exc:
        check_config_tool([str(path), '--no-color'])
    assert exc.value.code == 1
    assert message in capsys.readouterr().err


def test_check_config_files_ignores_disabled_steps():
    from hyperseti.config import check_config_files, default_config

    check_config_files(merge_config({'screening': {'enabled': False, 'rules': 'missing'},
                                     'classification': {'enabled': False, 'catalogs': 'missing'}}))
    for preset in ('standard', 'cadence', 'gbt', 'wideband'):
        check_config_files(default_config(preset))


def test_check_config_directory_and_max_hint(tmp_path, capsys):
    from hyperseti.cli.check_config import cmd_tool as check_config_tool

    with pytest.raises(SystemExit) as exc:
        check_config_tool([str(tmp_path)])
    assert exc.value.code == 1
    capsys.readouterr()
    check_config_tool(['--explain', 'hitsearch.comb_blanking.max_blank_frac', '--no-color'])
    assert '<= 1.0' in capsys.readouterr().out

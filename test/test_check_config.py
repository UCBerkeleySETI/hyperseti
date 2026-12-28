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
    assert 'hitsearch.boxcar_search' in out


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

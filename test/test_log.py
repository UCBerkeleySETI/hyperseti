import logbook
import pytest

from hyperseti.utils.gpu import HAS_CUPY
from hyperseti.utils.log import (FILE_LOG_FORMAT, get_logger, get_stage_logger, restore_pipeline_log_levels,
                                 set_log_level, set_pipeline_log_level, update_levels)


def test_log(capsys):
    log = get_logger('hyperseti.dedoppler')

    update_levels('info')
    log.info("Hello")
    out = capsys.readouterr().out
    assert out.splitlines() == ["[hyperseti.dedoppler] Hello"]

    update_levels("critical")
    log.critical("Uh-oh!")
    log.info("Won't see this")
    out = capsys.readouterr().out
    assert out.splitlines() == ["[hyperseti.dedoppler] CRITICAL: Uh-oh!"]

    set_log_level("notice")
    log.notice("This is a notice")
    log.info("won't see this though")
    out = capsys.readouterr().out
    assert out.splitlines() == ["[hyperseti.dedoppler] This is a notice"]


def test_no_duplicate_lines_with_file_handler(tmp_path, capsys):
    """Pushing a FileHandler with bubble=True must emit once to stdout and once to file."""
    log = get_stage_logger('find_et', 'hitsearch')
    set_log_level('info')
    logfile = tmp_path / 'run.log'
    fh = logbook.FileHandler(str(logfile), bubble=True)
    fh.format_string = FILE_LOG_FORMAT
    fh.push_application()
    try:
        log.info("iter 1/4: 14 new hits")
    finally:
        fh.pop_application()
        fh.close()

    stdout_lines = capsys.readouterr().out.splitlines()
    file_lines = logfile.read_text().splitlines()
    assert stdout_lines == ["[find_et > hitsearch] iter 1/4: 14 new hits"]
    assert len(file_lines) == 1
    assert "INFO: [find_et > hitsearch] iter 1/4: 14 new hits" in file_lines[0]


def test_stage_logger_hierarchy_and_debug_prefix():
    """Debug prefixes match child stage loggers using either '.' or ' > '."""
    l_root = get_logger('find_et')
    l_pp = get_stage_logger('find_et', 'preprocess')
    l_norm = get_stage_logger('find_et', 'preprocess', 'normalize')
    l_hs = get_stage_logger('find_et', 'hitsearch')

    assert l_norm.name == 'find_et > preprocess > normalize'

    set_log_level('warning', debug=['find_et.preprocess'])
    assert l_root.level == logbook.WARNING
    assert l_pp.level == logbook.DEBUG
    assert l_norm.level == logbook.DEBUG
    assert l_hs.level == logbook.WARNING

    # Also works with ' > ' syntax and propagates to newly created child loggers
    set_log_level('warning', debug=['find_et > preprocess'])
    l_new_child = get_stage_logger('find_et', 'preprocess', '_test_child')
    assert l_new_child.level == logbook.DEBUG

    set_log_level('info')


def test_set_and_restore_pipeline_log_levels():
    l_pp = get_stage_logger('find_et', 'preprocess', 'normalize')
    l_other = get_logger('hyperseti.utils')
    set_log_level('info')

    prev = set_pipeline_log_level('warning')
    try:
        assert l_pp.level == logbook.WARNING
        assert l_other.level == logbook.INFO
    finally:
        restore_pipeline_log_levels(prev)

    assert l_pp.level == logbook.INFO


@pytest.mark.skipif(not HAS_CUPY, reason="Requires CuPy / GPU")
def test_find_et_log_output_no_duplicates_and_yaml_channels(tmp_path, capsys):
    """End-to-end find_et with log_output emits each line once using YAML stage channels."""
    import numpy as np
    from astropy import units as u
    from hyperseti.core.data_array import DataArray
    from hyperseti.core.dimension_scale import DimensionScale, TimeScale
    from hyperseti.pipeline import find_et

    rng = np.random.default_rng(42)
    data = rng.gamma(2.0, 1.0, size=(8, 1, 256)).astype(np.float32)     # SK near 1, so not flagged
    da = DataArray(
        data,
        dims=('time', 'beam_id', 'frequency'),
        scales={
            'time': TimeScale('time', 59000.0, 1.0, 8, time_format='mjd', time_delta_format='sec'),
            'beam_id': DimensionScale('beam_id', 0, 1, 1, units=''),
            'frequency': DimensionScale('frequency', 1420.0, 1e-6, 256, units='MHz'),
        },
        attrs={'source_name': 'test', 'telescope_id': 6},
    )

    set_log_level('info')
    log_path = tmp_path / 'search.log'
    with find_et(da, gulp_size=256, log_output=str(log_path), verbose=True):
        pass

    stdout_lines = capsys.readouterr().out.splitlines()
    file_lines = log_path.read_text().splitlines()

    # Every line printed to stdout should appear once (no adjacent duplicates)
    assert len(stdout_lines) > 0
    for a, b in zip(stdout_lines, stdout_lines[1:]):
        assert a != b, f"Duplicate consecutive log line: {a!r}"

    # YAML-structured channels should appear in stdout and log file
    stdout_text = "\n".join(stdout_lines)
    assert "[find_et]" in stdout_text
    assert "[find_et > pipeline]" in stdout_text
    assert "[find_et > preprocess > normalize]" in stdout_text
    assert "[find_et > hitsearch]" in stdout_text
    assert "[find_et > output]" in stdout_text

    # File log has same line count as stdout (excluding the post-return @timeme line)
    non_timer_stdout = [ln for ln in stdout_lines if not ln.startswith("[hyperseti.timer]")]
    assert len(file_lines) == len(non_timer_stdout)


def test_log_no_mutable_default_leak():
    from hyperseti.utils.log import update_levels

    set_log_level("warning")
    update_levels("warning")


def test_logger_registry_views():
    from hyperseti.utils import log

    logger = log.get_logger('hyperseti.test_registry_views')
    assert 'hyperseti.test_registry_views' in log.logger_name_list
    assert any(lgr is logger for lgr in log.logger_list)


def test_log_level_case_insensitive_and_lazy_propagation():
    import logbook
    import pytest
    from hyperseti.utils.log import get_logger

    try:
        set_log_level('warning')
        lazy_log = get_logger('hyperseti._test_lazy_propagation')
        assert lazy_log.level == logbook.WARNING
        with pytest.raises(ValueError):
            set_log_level('NOT_A_VALID_LEVEL')
    finally:
        set_log_level('info')

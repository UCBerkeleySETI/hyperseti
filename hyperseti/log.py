# Logging setup
# See https://logbook.readthedocs.io/en/stable/libraries.html
# Levels are:
#   critical - for errors that lead to termination
#   error - for errors that occur, but are handled
#   warning - for exceptional circumstances that might not be errors
#   notice - for non-error messages you usually want to see
#   info - for normal operational progress messages
#   debug - for detailed diagnostic messages
from __future__ import annotations

import logging
import sys
import logbook
from logbook import Logger, StreamHandler

from .singletons import logger_name_list, logger_list

STAGE_SEP = ' > '
_DEFAULT_SCREEN_FORMAT = '[{record.channel}] {record.message}'
FILE_LOG_FORMAT = '[{record.time:%Y-%m-%d %H:%M:%S}] {record.level_name}: [{record.channel}] {record.message}'


class _CurrentStream:
    """Proxy that always forwards writes to the current ``sys.<name>`` stream.

    This allows ``pytest`` ``capsys`` and ``contextlib.redirect_stdout`` to capture
    log output even though the handler is created at import time.
    """

    def __init__(self, stream_name: str = 'stdout'):
        self._stream_name = stream_name

    def _stream(self):
        return getattr(sys, self._stream_name)

    def write(self, data: str) -> int:
        return self._stream().write(data)

    def flush(self) -> None:
        self._stream().flush()

    def isatty(self) -> bool:
        return self._stream().isatty()

    @property
    def encoding(self) -> str | None:
        return getattr(self._stream(), 'encoding', None)


class _ScreenHandler(StreamHandler):
    """StreamHandler writing to current stdout without bubbling."""

    def format(self, record: logbook.LogRecord) -> str:
        if self.format_string == _DEFAULT_SCREEN_FORMAT and record.level >= logbook.WARNING:
            return f'[{record.channel}] {record.level_name}: {record.message}'
        return super().format(record)


# Start logging to screen (stdout); bubble=False prevents duplicate emission
log_to_screen = _ScreenHandler(_CurrentStream('stdout'), bubble=False)
log_to_screen.format_string = _DEFAULT_SCREEN_FORMAT
log_to_screen.push_application()

# Disable verbose hdf5plugin warning
# https://github.com/silx-kit/hdf5plugin/issues/157
logging.getLogger('hdf5plugin').setLevel(logging.ERROR)

LOG_LEVELS = {
    'critical': logbook.CRITICAL,
    'error': logbook.ERROR,
    'warning': logbook.WARNING,
    'notice': logbook.NOTICE,
    'info': logbook.INFO,
    'debug': logbook.DEBUG,
}

_loggers: dict[str, Logger] = {}
_default_level: int = logbook.WARNING
_level_explicitly_set: bool = False
_debug_names: set[str] = set()


def _normalize_logger_name(name: str) -> str:
    """Normalize ' > ' stage separators to '.' for hierarchical prefix matching."""
    return name.replace(STAGE_SEP, '.')


def _is_pipeline_logger(name: str) -> bool:
    """Return True if ``name`` is ``'find_et'`` or a ``'find_et > ...'`` stage logger."""
    return name == 'find_et' or name.startswith('find_et' + STAGE_SEP)


def _matches_debug(logger_name: str, debug_names: set[str]) -> bool:
    """Return True if ``logger_name`` matches or is a child of any entry in ``debug_names``."""
    if not debug_names:
        return False
    norm = _normalize_logger_name(logger_name)
    for target in debug_names:
        norm_target = _normalize_logger_name(target)
        if norm == norm_target or norm.startswith(norm_target + '.'):
            return True
    return False


def _initial_level_for(name: str) -> int:
    """Determine initial level for a newly created logger."""
    if _matches_debug(name, _debug_names):
        return logbook.DEBUG
    if not _level_explicitly_set and _is_pipeline_logger(name):
        return logbook.INFO
    return _default_level


def _resolve_level(level: str | int) -> int:
    """Resolve a log level name (case-insensitive) or integer constant to a logbook level."""
    if isinstance(level, str):
        key = level.lower()
        if key not in LOG_LEVELS:
            raise ValueError(f"Unknown log level '{level}'. Expected one of {sorted(LOG_LEVELS)}")
        return LOG_LEVELS[key]
    if isinstance(level, int) and not isinstance(level, bool):
        return level
    raise ValueError(f"Invalid log level {level!r}; expected a level name or integer constant")


def set_log_level(level: str | int, debug: list[str] | None = None) -> None:
    """Set global logging level for hyperseti calls.

    Applies to all existing loggers and any loggers created subsequently via
    ``get_logger()`` or ``get_stage_logger()``.

    Args:
        level (str or int): one of (critical, error, warning, notice, info, debug),
            or a logbook level constant.
        debug (list of str): Logger names (e.g. ``'hyperseti.dedoppler'`` or
            ``'find_et.preprocess'``) to set to DEBUG instead of ``level``.
            Matches child stage loggers as well. None means no exceptions.
    """
    update_levels(level, debug)


def update_levels(arg_group_level: str | int, arg_debug_name_list: list[str] | None = None) -> None:
    """Update logging levels for existing and future hyperseti loggers.

    Args:
        arg_group_level (str or int): Level to set loggers to: a name from LOG_LEVELS
            or a logbook level constant.
        arg_debug_name_list (list of str): Logger names (or parent prefixes, using
            either ``'.'`` or ``' > '``) to set to DEBUG instead. None means no exceptions.
    """
    global _default_level, _level_explicitly_set, _debug_names
    resolved = _resolve_level(arg_group_level)
    debug_set = set(arg_debug_name_list) if arg_debug_name_list is not None else set()
    _default_level = resolved
    _level_explicitly_set = True
    _debug_names = debug_set

    for logger_name, lgr in _loggers.items():
        lgr.level = logbook.DEBUG if _matches_debug(logger_name, debug_set) else resolved

    for ix, logger_name in enumerate(logger_name_list):
        if logger_name not in _loggers:
            logger_list[ix].level = logbook.DEBUG if _matches_debug(logger_name, debug_set) else resolved


def get_logger(arg_name: str, level: str | int | None = None) -> Logger:
    """Return the named logbook logger, creating and registering it on first call.

    New loggers inherit the global level and debug exceptions last set by
    ``set_log_level()`` / ``update_levels()`` unless an explicit ``level`` is passed.
    Pipeline stage loggers (``'find_et'`` and ``'find_et > ...'``) default to INFO
    until ``set_log_level()`` / ``update_levels()`` is called.

    Args:
        arg_name (str): Logger name, e.g. ``'hyperseti.utils'`` or ``'find_et > hitsearch'``.
        level (str or int or None): Sets logger level to one of (critical, error,
            warning, notice, info, debug) or a logbook level constant. None uses the
            current global level for a new logger, or leaves an existing one unchanged.

    Returns:
        Logger: The logbook logger registered under ``arg_name`` (an existing one is reused).
    """
    if arg_name in _loggers:
        logger = _loggers[arg_name]
    elif arg_name in logger_name_list:
        logger = logger_list[logger_name_list.index(arg_name)]
        _loggers[arg_name] = logger
    else:
        logger = Logger(arg_name)
        logger.level = _initial_level_for(arg_name)
        _loggers[arg_name] = logger
        logger_name_list.append(arg_name)
        logger_list.append(logger)

    if level is not None:
        logger.level = _resolve_level(level)
    return logger


def get_stage_logger(*parts: str, level: str | int | None = None) -> Logger:
    """Return a hierarchical pipeline stage logger matching the YAML config structure.

    For example, ``get_stage_logger('find_et', 'preprocess', 'normalize')`` returns
    the logger named ``'find_et > preprocess > normalize'``.

    Args:
        *parts (str): Hierarchy path components.
        level (str or int or None): Optional explicit log level.

    Returns:
        Logger: The registered logbook logger.
    """
    return get_logger(STAGE_SEP.join(parts), level=level)


def set_pipeline_log_level(level: str | int) -> dict[str, int]:
    """Set the level on ``'find_et'`` and all registered ``'find_et > ...'`` loggers.

    Args:
        level (str or int): Target log level.

    Returns:
        dict[str, int]: Previous level per affected logger (pass to
            ``restore_pipeline_log_levels``).
    """
    resolved = _resolve_level(level)
    prev: dict[str, int] = {}
    for name, lgr in _loggers.items():
        if _is_pipeline_logger(name):
            prev[name] = lgr.level
            lgr.level = resolved
    return prev


def restore_pipeline_log_levels(prev: dict[str, int]) -> None:
    """Restore logger levels previously captured by ``set_pipeline_log_level``."""
    for name, lvl in prev.items():
        if name in _loggers:
            _loggers[name].level = lvl

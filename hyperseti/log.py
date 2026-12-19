# Logging setup
# See https://logbook.readthedocs.io/en/stable/libraries.html
# Levels are:
#   critical - for errors that lead to termination
#   error - for errors that occur, but are handled
#   warning - for exceptional circumstances that might not be errors
#   notice - for non-error messages you usually want to see
#   info - for messages you usually don't want to see
#   debug - for debug messages

import sys
import logbook
from logbook import Logger, StreamHandler

# Start logging to screen (stdout)
log_to_screen = StreamHandler(sys.stdout, bubble=True)
log_to_screen.format_string = '[{record.channel}] {record.message}'
log_to_screen.push_application()

# Disable verbose hdf5plugin warning 
# https://github.com/silx-kit/hdf5plugin/issues/157
import logging
logging.getLogger('hdf5plugin').setLevel(logging.ERROR)

from .singletons import logger_name_list, logger_list

LOG_LEVELS = {
    'critical': logbook.CRITICAL,
    'error': logbook.ERROR,
    'warning': logbook.WARNING,
    'notice': logbook.NOTICE,
    'info': logbook.INFO,
    'debug': logbook.DEBUG
}

_loggers: dict[str, Logger] = {}
_default_level: int = logbook.WARNING
_debug_names: set[str] = set()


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
    """ Set global logging level for hyperseti calls

    Applies to all existing loggers and any loggers created subsequently via
    ``get_logger()``.

    Args:
        level (str or int): one of (critical, error, warning, notice, info, debug),
            or a logbook level constant.
        debug (list of str): Logger names (e.g. ``'hyperseti.dedoppler'``) to set to
            DEBUG instead of ``level``. None means no exceptions.
    """
    update_levels(level, debug)


def update_levels(arg_group_level: str | int, arg_debug_name_list: list[str] | None = None) -> None:
    """ Update logging levels for existing and future hyperseti loggers.

    Args:
        arg_group_level (str or int): Level to set loggers to: a name from LOG_LEVELS
            or a logbook level constant.
        arg_debug_name_list (list of str): Logger names to set to DEBUG instead. None
            means no exceptions.
    """
    global _default_level, _debug_names
    resolved = _resolve_level(arg_group_level)
    debug_set = set(arg_debug_name_list) if arg_debug_name_list is not None else set()
    _default_level = resolved
    _debug_names = debug_set

    for logger_name, lgr in _loggers.items():
        lgr.level = logbook.DEBUG if logger_name in debug_set else resolved

    for ix, logger_name in enumerate(logger_name_list):
        if logger_name not in _loggers:
            logger_list[ix].level = logbook.DEBUG if logger_name in debug_set else resolved


def get_logger(arg_name: str, level: str | int | None = None) -> Logger:
    """ Return the named logbook logger, creating and registering it on first call.

    New loggers inherit the global level and debug exceptions last set by
    ``set_log_level()`` / ``update_levels()`` unless an explicit ``level`` is passed.

    Args:
        arg_name (str): Logger name, e.g. hyperseti.utils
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
        logger.level = logbook.DEBUG if arg_name in _debug_names else _default_level
        _loggers[arg_name] = logger
        logger_name_list.append(arg_name)
        logger_list.append(logger)

    if level is not None:
        logger.level = _resolve_level(level)
    return logger

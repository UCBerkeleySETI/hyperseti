"""Path sandboxing (HYPERSETI_MCP_ROOTS), output checks, and safe hit-query evaluation."""
from __future__ import annotations

import ast
import os
import re
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

# A quoted string, or a backticked column name (group 1), in a hit query
_BACKTICK_OR_STRING = re.compile(r'"(?:\\.|[^"\\])*"' r"|'(?:\\.|[^'\\])*'" r'|`([^`]*)`')

# Functions allowed in hit queries (the elementwise ones that pandas implements itself)
QUERY_FUNCTIONS = frozenset({'abs', 'sqrt', 'exp', 'log', 'log10', 'log1p', 'expm1', 'floor', 'ceil',
                             'sin', 'cos', 'tan', 'arcsin', 'arccos', 'arctan', 'arctan2',
                             'sinh', 'cosh', 'tanh'})

# Syntax allowed in hit queries: column names, literals, comparisons, arithmetic, boolean logic
_QUERY_NODES = (ast.Expression, ast.Name, ast.Load, ast.Constant, ast.List, ast.Tuple, ast.Call,
                ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.Invert, ast.USub, ast.UAdd,
                ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
                ast.BitAnd, ast.BitOr, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt,
                ast.GtE, ast.In, ast.NotIn)

# Largest power of a constant in a hit query (Python integers have no size limit)
MAX_QUERY_EXPONENT = 32


def _allowed_roots() -> list[Path]:
    """Directories named in HYPERSETI_MCP_ROOTS (empty list means no restriction)."""
    raw = os.environ.get('HYPERSETI_MCP_ROOTS', '')
    return [Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()]


def _in_allowed_roots(resolved: Path) -> bool:
    """True if ``resolved`` (a path with symlinks already resolved) may be accessed."""
    roots = _allowed_roots()
    return not roots or any(resolved.is_relative_to(r) for r in roots)


def _check_path(path: str, must_exist: bool = True) -> Path:
    """Resolve ``path`` and check it against HYPERSETI_MCP_ROOTS.

    Raises:
        PermissionError: If the path is outside every allowed root.
        FileNotFoundError: If ``must_exist`` and the path does not exist.
    """
    p = Path(path).expanduser().resolve()
    if not _in_allowed_roots(p):
        roots = _allowed_roots()
        raise PermissionError(f"{p} is outside the directories allowed by HYPERSETI_MCP_ROOTS: "
                              f"{[str(r) for r in roots]}")
    if must_exist and not p.exists():
        raise FileNotFoundError(f"{p} does not exist")
    return p


def _is_hit_database(path: Path) -> bool:
    """True for names that find_et writes as a hit database (anything not csv/dat/hits/stamps)."""
    name = path.name.lower()
    return not name.endswith(('.csv', '.dat', '.hits', '.stamps', '.stamps.h5'))


def _is_existing_hit_database(path: Path) -> bool:
    """True if ``path`` already holds a hit database: a Parquet directory or an HDF5 hitdb."""
    from hyperseti.io.hit_db import DB_CLASS, is_parquet_hit_database
    if path.is_dir():
        return is_parquet_hit_database(path)
    import h5py
    if not (path.is_file() and h5py.is_hdf5(path)):
        return False
    try:
        with h5py.File(path, 'r') as h5:
            cls = h5.attrs.get('CLASS')
            if isinstance(cls, bytes):
                cls = cls.decode(errors='ignore')
            return cls == DB_CLASS
    except OSError:
        return False


def _check_parent(p: Path) -> None:
    if not p.parent.is_dir():
        raise FileNotFoundError(f"Output directory {p.parent} does not exist")


def _check_hitdb_output(path: str) -> Path:
    """Resolve a hit database output path.

    An existing hit database is allowed, because observations are appended to it (replacing
    one of them is controlled separately). Anything else at that path is refused, and so are
    the names of flat hit files (such as ``.csv``).
    """
    p = _check_path(path, must_exist=False)
    if not _is_hit_database(p):
        raise ValueError(f"{p} is not a hit database name; use e.g. {p.stem}.hitdb")
    if p.exists() and not _is_existing_hit_database(p):
        raise FileExistsError(f"{p} exists and is not a hyperseti hit database; choose another output path")
    _check_parent(p)
    return p


def _check_flat_output(path: str, overwrite: bool) -> Path:
    """Resolve a flat file output path (e.g. PNG or CSV); refuse to overwrite unless allowed.

    Directories and hit databases are never replaced by a flat file.
    """
    p = _check_path(path, must_exist=False)
    if p.is_dir() or (p.exists() and _is_existing_hit_database(p)):
        raise FileExistsError(f"{p} is a directory or hit database; choose another output path")
    if p.exists() and not overwrite:
        raise FileExistsError(f"{p} exists; pass overwrite=true to replace it")
    _check_parent(p)
    return p


def _check_output(path: str, overwrite: bool) -> Path:
    """Resolve a hit table output path: a hit database or a flat file, by its name."""
    if _is_hit_database(_check_path(path, must_exist=False)):
        return _check_hitdb_output(path)
    return _check_flat_output(path, overwrite)


def _refuse_existing_obs(db_path: Path, obs_ids: list[str]) -> None:
    """Raise FileExistsError if the hit database already holds any of ``obs_ids``."""
    if not db_path.exists():
        return
    from hyperseti.io import HitDatabase
    with HitDatabase(str(db_path), mode='r') as db:
        clash = sorted(set(obs_ids) & set(db.list_obs()))
    if clash:
        raise FileExistsError(f"{db_path} already holds {clash}; pass overwrite=true to replace")


def _check_scan_db(db_path: Path, files: list[str], overwrite: bool) -> None:
    """Check that several files can be stored in one hit database, each under its file name."""
    names = [os.path.basename(f) for f in files]
    repeated = sorted(name for name, n in Counter(names).items() if n > 1)
    if repeated:
        raise ValueError(f"Observations are named by file name, but several files are called {repeated}; "
                         "rename them or use separate hit databases")
    if not overwrite:
        _refuse_existing_obs(db_path, names)


def _check_named_file(value: str, bundled: list[str], must_exist: bool = True,
                      bundled_dir: str | None = None) -> str:
    """Check an option that is either the name of a bundled file or a path.

    Args:
        value (str): Bundled name (with or without ``.yaml``) or a path.
        bundled (list of str): Names of the bundled files, without extension.
        must_exist (bool): Raise if a path does not exist.
        bundled_dir (str or None): Directory holding the bundled YAML files; if a local
            file with the same name exists in CWD, returns the bundled path directly so
            a CWD file outside HYPERSETI_MCP_ROOTS cannot shadow the bundled file.

    Returns:
        str: ``value`` (or the bundled file path if shadowed in CWD) for a bundled name,
            else the resolved path.

    Raises:
        PermissionError: If the path is outside HYPERSETI_MCP_ROOTS.
    """
    stem = value.removesuffix('.yaml')
    if stem in bundled:
        if bundled_dir is not None and os.path.exists(value):
            return os.path.join(bundled_dir, f'{stem}.yaml')
        return value
    if os.path.basename(value) == value and not os.path.lexists(value):
        return value      # a misspelt name: the loader's error lists the bundled ones
    return str(_check_path(value, must_exist=must_exist))


def _classify_path(p: Path) -> str | None:
    """Return a short category for SETI-relevant files/directories, or None to ignore."""
    if p.is_dir():
        return 'hitdb' if _is_existing_hit_database(p) else None
    name = p.name.lower()
    if name.endswith('.stamps.h5'):
        return 'stamps'
    if name.endswith(('.h5', '.hdf5')):
        return 'hitdb' if _is_existing_hit_database(p) else 'data'
    if name.endswith('.fil'):
        return 'data'
    if name.endswith(('.csv', '.dat', '.hits')):
        return 'hits'
    if name.endswith(('.yaml', '.yml')):
        return 'config'
    return None


def _dir_size_bytes(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob('*') if f.is_file())


def _check_arithmetic(node: ast.BinOp) -> None:
    """Refuse arithmetic on constants that could take unbounded time or memory.

    Python evaluates constants with unlimited precision, so ``9**9**9`` or ``'a' * 10**12``
    would hang the server or fill its memory.

    Raises:
        ValueError: If the operation repeats text or a list, or raises to a large or nested power.
    """
    for operand in (node.left, node.right):
        if (isinstance(operand, (ast.List, ast.Tuple))
                or (isinstance(operand, ast.Constant) and isinstance(operand.value, (str, bytes)))):
            raise ValueError("Arithmetic in a query only works on numbers and columns")
    has_column = any(isinstance(n, ast.Name) for n in ast.walk(node))
    if isinstance(node.op, ast.Pow) and not has_column:
        exponent = node.right.operand if isinstance(node.right, ast.UnaryOp) else node.right
        if not (isinstance(exponent, ast.Constant) and isinstance(exponent.value, (int, float))
                and exponent.value <= MAX_QUERY_EXPONENT):
            raise ValueError(f"A power of a constant in a query must be a number up to {MAX_QUERY_EXPONENT}")
        if any(isinstance(n, ast.Pow) for n in ast.walk(node.left)):
            raise ValueError("A power of a power is not allowed in a query")


def _check_query(expr: str) -> None:
    """Check that a hit query only compares and combines columns.

    ``DataFrame.eval`` can reach Python objects through ``@name`` and attribute access, which
    would let a query run arbitrary code. Only the syntax in ``_QUERY_NODES`` and calls to
    ``QUERY_FUNCTIONS`` are accepted.

    Raises:
        ValueError: If the expression is not valid or uses anything else.
    """
    # pandas evaluates each line separately, so more than one could hide code in a string
    if len(expr.splitlines()) != 1:
        raise ValueError("query must be a single, non-empty line")
    try:
        tree = ast.parse(expr, mode='eval')
    except SyntaxError as err:
        raise ValueError(f"Invalid query {expr!r}: {err.msg} ('@' variables are not supported)") from err
    for node in ast.walk(tree):
        if not isinstance(node, _QUERY_NODES):
            raise ValueError(f"{type(node).__name__} is not allowed in a query; use column names, "
                             f"comparisons, arithmetic, and/or/not/in, and {sorted(QUERY_FUNCTIONS)}")
        if isinstance(node, ast.Call) and (node.keywords or not isinstance(node.func, ast.Name)
                                           or node.func.id not in QUERY_FUNCTIONS):
            raise ValueError(f"Only these functions are allowed in a query: {sorted(QUERY_FUNCTIONS)}")
        if isinstance(node, ast.Name) and node.id.startswith('__'):
            raise ValueError(f"Name {node.id!r} is not allowed in a query")
        if isinstance(node, ast.BinOp):
            _check_arithmetic(node)


def _query_hits(df: pd.DataFrame, expr: str) -> pd.DataFrame:
    """Rows of ``df`` that satisfy a pandas-style query, evaluated without access to Python objects.

    Args:
        df (pd.DataFrame): Hit table.
        expr (str): Condition on the columns, e.g. ``"snr > 30 and abs(drift_rate) > 0.05"``.
            Backticks quote column names that are not identifiers.

    Raises:
        ValueError: If the query is not allowed or is not a condition.
    """
    # Give backticked columns plain names, so that pandas parses exactly the text checked here
    renamed: dict[str, str] = {}

    def _plain_name(match: re.Match) -> str:
        name = match.group(1)
        if name is None:             # a quoted string: leave it alone
            return match.group(0)
        if name not in df.columns:
            raise ValueError(f"Unknown column {name!r} in query. Available: {list(df.columns)}")
        return renamed.setdefault(name, f'quoted_column_{len(renamed)}_')

    plain = _BACKTICK_OR_STRING.sub(_plain_name, expr.strip())
    _check_query(plain)
    if len(df) == 0:
        return df
    import pandas as pd
    mask = df.rename(columns=renamed).eval(plain, local_dict={}, global_dict={})
    if not (isinstance(mask, pd.Series) and pd.api.types.is_bool_dtype(mask)):
        raise ValueError(f"query must be a condition on the columns, such as 'snr > 30'; got {expr!r}")
    return df[mask]

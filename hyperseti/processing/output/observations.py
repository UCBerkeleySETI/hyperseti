"""Observation names in a hit database, and storing the hits of several files under them."""
from __future__ import annotations

import os
from collections.abc import Callable


def _obs_id(filename: str | os.PathLike) -> str:
    """Observation name of an input file in a hit database: its basename."""
    return os.path.basename(os.fspath(filename))


def _check_unique_names(filenames: list[str | os.PathLike], name_of: Callable[[str | os.PathLike], str | None],
                        what: str) -> None:
    """Raise ValueError if two input files would be stored under the same name."""
    first: dict[str, str] = {}
    for fn in filenames:
        name = name_of(fn)
        if name is None:
            continue
        if name in first:
            raise ValueError(f"{first[name]} and {os.fspath(fn)} would both be written as {what} '{name}': "
                             f"rename one, or search them separately")
        first[name] = os.fspath(fn)


def _store_hits(filename_out: str | os.PathLike, res: dict, overwrite_obs: bool) -> None:
    """Add one iter_find_et result to a hit database, under the input file's basename.

    Raises:
        FileExistsError: If the observation is already there and overwrite_obs is False.
    """
    from ...io.hit_db import HitDatabase
    obs_id = _obs_id(res['filename'])
    with HitDatabase(filename_out, mode='a') as db:
        if obs_id in db.list_obs() and not overwrite_obs:
            raise FileExistsError(f"{filename_out} already holds observation '{obs_id}'")
        db.add_obs(obs_id, res['hits'], input_filename=res['filename'], config=res['config'],
                   overwrite=overwrite_obs)


def _check_existing_obs(filename_out: str | os.PathLike, filenames: list[str | os.PathLike],
                        overwrite_obs: bool) -> None:
    """Fail fast before searching if overwrite_obs=False and any obs_id already exists."""
    if overwrite_obs or filename_out is None or not os.path.exists(filename_out):
        return
    from ...io.hit_db import HitDatabase
    with HitDatabase(filename_out, mode='r') as db:
        existing = set(db.list_obs())
    for fn in filenames:
        obs_id = _obs_id(fn)
        if obs_id in existing:
            raise FileExistsError(f"{filename_out} already holds observation '{obs_id}'")

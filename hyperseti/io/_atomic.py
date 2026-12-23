"""Write output files so that a failed write never damages an existing file."""
from __future__ import annotations

import os
import uuid
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def atomic_write(filename: str | os.PathLike, input_filename: str | os.PathLike | None = None) -> Iterator[str]:
    """Yield a temporary path that replaces ``filename`` once the block completes.

    The temporary file is in the same directory, so the replacement is atomic: readers see
    either the old file or the complete new one. If the block raises, the temporary file is
    removed and any existing ``filename`` is left as it was.

    Args:
        filename (str or PathLike): Output file. Symbolic links are followed. An existing
            path that is not a regular file (e.g. ``/dev/stdout``) is written directly.
        input_filename (str, PathLike or None): File the output is derived from, which must
            not be replaced.

    Yields:
        str: Path to write to.

    Raises:
        ValueError: If ``filename`` is the same file as ``input_filename``.
    """
    target = os.path.realpath(os.fspath(filename))
    if os.path.exists(target):
        if input_filename and os.path.exists(input_filename) and os.path.samefile(target, input_filename):
            raise ValueError(f"Refusing to overwrite the input data file: {os.fspath(filename)}")
        if not os.path.isfile(target):
            yield target
            return

    folder, name = os.path.split(target)
    tmp = os.path.join(folder, f'.{name}.{uuid.uuid4().hex}.tmp')
    try:
        yield tmp
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

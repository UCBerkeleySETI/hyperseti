"""hyperseti_convert_hitdb: convert a hit database between HDF5 and Parquet layouts."""
from __future__ import annotations

from argparse import ArgumentParser

from ..io.hit_db import convert_hit_database
from ..utils.log import get_cli_logger

logger = get_cli_logger('hyperseti.convert_hitdb')


def cmd_convert(args: list[str] | None = None) -> None:
    """Console entry point ``hyperseti_convert_hitdb``: convert a hit database between layouts."""
    p = ArgumentParser(description="Copy a hyperseti hit database into another layout (default: HDF5 to "
                                   "Parquet), keeping every observation's hits and metadata.")
    p.add_argument('src', help="Source hit database (an HDF5 file or a Parquet directory).")
    p.add_argument('dst', help="Destination hit database (created if missing).")
    p.add_argument('--format', choices=('parquet', 'hdf5', 'auto'), default='parquet',
                   help="Layout of a new destination (default: parquet; auto: from the name).")
    p.add_argument('--overwrite-obs', action='store_true',
                   help="Replace observations the destination already holds.")
    a = p.parse_args(args)
    n = convert_hit_database(a.src, a.dst, format=a.format, overwrite_obs=a.overwrite_obs)
    logger.info(f"Copied {n} observation{'s' if n != 1 else ''} from {a.src} to {a.dst}")


if __name__ == '__main__':
    cmd_convert()

"""parkes_uwl.py: Run hyperseti on a Parkes UWL session at BLPD.

Runs a hit search on all blcXY subfolders within a session folder,
e.g. /datag/collate_mb/PKS_0620_2020-06-11T11:00
"""
import glob
import os
import pprint
import sys
import time
from datetime import datetime, timezone

from astropy.time import Time

from hyperseti import HitDatabase, find_et
from hyperseti.config import load_config

fpath = '/datag/collate_mb/PKS_0620_2020-06-11T11:00'
config_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'parkes_uwl.yaml')
hit_db = '2024_07_18-pks_uwl.hitdb'                    # Output HitDatabase filename
hires_suffix = '.0000.h5'                              # Suffix identifying hi-freq res data
hires_ext = f'*{hires_suffix}'
gpu_id = 0                                             # GPU device to attach to
gulp_size = 2**19                                      # ~1 MHz per gulp (2^19 = 524288, chan_bw ~ 2 Hz)
n_overlap = 'auto'                                     # Overlap wide enough for any drift up to max_dd

folders_to_skip = {'blc00', 'blc01', 'blc02', 'blc03'}  # Skip low-band nodes

# Setup
ts = Time(datetime.now(timezone.utc)).isot
errlog_fn = f'errors_{ts}.log'

# Load config and discover blcXX folders
blc_folders = [
    d for d in sorted(glob.glob(os.path.join(fpath, 'blc*')))
    if os.path.basename(d) not in folders_to_skip
]

config = load_config(config_file)
pprint.pprint(config)
print("Subfolders:")
pprint.pprint(blc_folders)

# Append mode keeps the observations already in the database (a repeated obs_id is replaced)
with HitDatabase(hit_db, mode='a') as db:
    for ff, folder in enumerate(blc_folders):
        filelist = sorted(glob.glob(os.path.join(folder, hires_ext)))
        blc_id = os.path.basename(folder)
        for ii, filename in enumerate(filelist):
            print(f"(node {ff + 1}/{len(blc_folders)}: file {ii + 1}/{len(filelist)}) Opening {filename}...")

            stem = os.path.basename(filename).replace('guppi_', '')
            if stem.endswith(hires_suffix):
                stem = stem[:-len(hires_suffix)]
            obs_id = f'{blc_id}_{stem}'

            try:
                # Search file by file and store hits into HitDatabase
                with find_et(
                    filename, config,
                    gulp_size=gulp_size,
                    n_overlap=n_overlap,
                    gpu_id=gpu_id,
                    filename_out=None,
                    log_output=False,
                    log_config=False,
                ) as hit_browser:
                    print(f"Saving {len(hit_browser)} hits to obs_id: {obs_id}")
                    hit_browser.to_db(db, obs_id=obs_id, overwrite=True)
            except KeyboardInterrupt:
                print("Keyboard interrupt, exiting...")
                sys.exit(0)
            except Exception as exc:
                now = datetime.now(timezone.utc).isoformat()
                with open(errlog_fn, 'a') as eh:
                    eh.write(f"[{now}] {filename}: {exc}\n")
                time.sleep(0.25)
                raise

    print(db.summary())

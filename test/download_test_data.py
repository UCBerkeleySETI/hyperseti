""" Download and prepare test data (Voyager 1, GBT 2020) into the hyperseti cache

Importing hyperseti.test_data downloads the test .h5 file (once, cached in
~/.hyperseti/cache) and generates the .fil and frequency-flipped copies.
Set HYPERSETI_TEST_DATA to a directory holding the .h5 file to skip the download.
"""
import os

FIGDIR = './test_figs/'

if __name__ == "__main__":
    if not os.path.exists(FIGDIR):
        print(f"Creating directory {FIGDIR}")
        os.mkdir(FIGDIR)

    from hyperseti import test_data
    print(f"Voyager h5:         {test_data.voyager_h5}")
    print(f"Voyager fil:        {test_data.voyager_fil}")
    print(f"Voyager h5 flipped: {test_data.voyager_h5_flipped}")

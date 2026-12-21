## Conda recipes

This recipe builds the conda package. From the repository root directory, run:

```
conda-build conda-recipe -c conda-forge
```

To upload the package to the [anaconda/technosignatures](https://anaconda.org/technosignatures/hyperseti) channel, run:

```
anaconda login
anaconda upload --user technosignatures ${CONDA_PREFIX}/conda-bld/linux-64/hyperseti-X-Y-Z.conda (older: ended with .tar.bz2)
```

You will need `anaconda-client` and `conda-build` installed:

```
mamba install -c conda-forge conda-build
mamba install -c conda-forge anaconda-client
```

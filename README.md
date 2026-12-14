# Rogue

Rogue comprises a set of tools used to identify and warn of oncoming extreme peaks in
implied volatility time series [1]. The notebooks in the `examples` directory
demonstrate the application of its core functions. These notebooks can be downloaded and run for
interactive plotly figures. 

This software was developed from the python scripts used in the original research [2].

[1] [Hayward, R., Lennon, O., & Biancalana, F. (2026). Real-time identification of the onset of financial rogue waves. arXiv preprint arXiv:2606.31475.](https://doi.org/10.48550/arXiv.2606.31475)

[2] Hayward, R., Biancalana, F., & Lennon, O. (2026). Real-time identification of the onset of financial rogue waves [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.23340063

# Installation

Install `rogue` for normal usage with 
```
pip install git+https://github.com/harrkee/rogue
```
`rogue` was developed and tested using python 3.12.

# Contributing

To contribute to `rogue`, clone the repo and install in editable mode with developer
dependencies:
```
pip install -e ".[dev]"
```
Install pre-commit hooks with 
```
pre-commit install
```
Please submit a pull request to contribute changes.

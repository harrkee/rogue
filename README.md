# Rogue

Rogue comprises a set of tools used to indentify and warn of oncoming extreme peaks in implied volatility time series [1]. The files ex_post_tutorial.ipynb, peaks_tutorial.ipynb, and real_time_tutorial.ipynb demostrate the application of its core functions.

[1] Hayward, R., Lennon, O., & Biancalana, F. (2026). Real-time identification of the onset of financial rogue waves. arXiv preprint arXiv:2606.31475.

# Installation

Install `rogue` for normal usage with 
```
pip install git+https://github.com/harrkee/rogue
```
`rogue` was developed and tested using python 3.12. Use other python versions at your own risk.

# Contributing

To contribute to `rogue`, clone the repo and install in editable mode with developer dependencies:
```
pip install -e ".[dev]"
```
Install pre-commit hooks with 
```
pre-commit install
```
Please submit a pull request to contribute changes.

# Banana Experiment

Learning a transport map from a Gaussian to Parno's rotated banana
distribution (eq. 2.36) with a neural network trained on the energy score.

## Setup
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

## Files
- data.py      banana sampler, exact map, inverse, density
- model.py     network T
- losses.py    energy loss and energy distance
- train.py     training loop and sweeps
- evaluate.py  metrics, diagnostics, plots
# nsbi-lhc-toolkit — `focus` branch

This is a reduced branch of [JamesCarzon/nsbi-lhc-toolkit](https://github.com/JamesCarzon/nsbi-lhc-toolkit)
(a fork of [iris-hep/nsbi-lhc-toolkit](https://github.com/iris-hep/nsbi-lhc-toolkit)). It holds only the
pieces used by the paper repository
[lee-group-cmu/focus-np-paper](https://github.com/lee-group-cmu/focus-np-paper) (branch `paper`), which
includes it as a git submodule. The full toolkit, including the neural simulation-based inference code,
is on `main` and upstream.

## Contents

- `src/nsbi_common_utils/`: configuration, dataset I/O, preselection-network training, binned
  (histogram) workspace building, the parametric model, likelihood inference, asymptotic cutoffs for
  the LRS and FTS statistics (`asymptotics`), and the truncated Student's t focus density (`trunct`).
- `examples/fair_higgs/scripts/`: FAIR Universe Higgs→ττ data chain:
  `data_loader` → `data_preprocessing` → `preselection_network`, plus `utils`.
- `examples/gmm_spike_slab/`: Gaussian-mixture simulator (`simulate_gmm`) and its analytic likelihood
  (`gmm_analytic`).

The configs and the studies that drive these scripts live in the paper repository.

## Install

```bash
pip install -e .
```

The paper's studies were run in a conda environment with Python 3.9; see the paper repository's
`environment.yml`.

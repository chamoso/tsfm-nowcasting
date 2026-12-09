# Real-time GDP nowcasting with time series foundation models

Code to reproduce a real-time evaluation of time series foundation models (Chronos-Bolt, Chronos-2, TimesFM 2.5, Lag-Llama) against econometric and machine-learning nowcasting benchmarks, on ALFRED vintages for the United States and OECD Real-Time Database vintages for other OECD economies.

## Setup

```bash
make setup                 # builds .venv311 (Python 3.11) with pinned dependencies
cp .env.example .env       # add a free FRED API key (fred.stlouisfed.org)
make test
```

`requirements-lock-py311.txt` and `requirements-lock-py39.txt` list the exact package versions used. Raw data are not redistributed: the download targets fetch them from the public ALFRED, OECD and New York Fed sources into `data/`.

## Reproduction

Run the targets in this order. Backtests take several hours each on a laptop; runs resume from saved predictions.

```bash
# United States
make all

# Cross-country confirmation
make oecd-download oecd-prepare oecd-run oecd-eval

# Short-sample benchmarks and completion controls
make phase2-prepare phase2-run phase2-eval phase2-us

# Naive completion benchmarks, effect sizes and robustness checks
make posthoc

# Tables
make latex-tables
```

Outputs are written to `results/`, `results_intl/`, `results_scarcity/`, `results_oecd/`, `results_phase2_us/` and `tables/`. Every run writes a `manifest.json` with the configuration hash, seeds and package versions.

## License

MIT

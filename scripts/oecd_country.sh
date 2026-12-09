#!/usr/bin/env bash
set -eu
C=$1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
export VECLIB_MAXIMUM_THREADS=${VECLIB_MAXIMUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv311/bin/python}
RUN="$PY -m src.experiments.run_backtest"
L=results_oecd/logs; mkdir -p "$L"
echo "$(date '+%F %T') $C start" >> "$L/status.txt"
$RUN --config "configs/oecd/data_${C}.yaml" --stage download > "$L/${C}_download.log" 2>&1
$RUN --config "configs/oecd/experiment_${C}.yaml" --stage select-dfm > "$L/${C}_select.log" 2>&1
$PY -m src.experiments.oecd_confirmation set-dfm "$C" >> "$L/${C}_select.log" 2>&1
$RUN --config "configs/oecd/experiment_${C}_w20.yaml" --stage backtest --families econ,tsfm > "$L/${C}_w20.log" 2>&1 &
W=$!
$RUN --config "configs/oecd/experiment_${C}.yaml" --stage backtest --families econ,tsfm > "$L/${C}_exp.log" 2>&1
$RUN --config "configs/oecd/experiment_${C}.yaml" --stage components > "$L/${C}_comp.log" 2>&1
$RUN --config "configs/oecd/experiment_${C}.yaml" --stage hybrid > "$L/${C}_hyb.log" 2>&1
wait $W
echo "$(date '+%F %T') $C done" >> "$L/status.txt"

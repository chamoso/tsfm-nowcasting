#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PIP_PY=${BOOTSTRAP_PYTHON:-python3}
"$PIP_PY" -m pip install --user -q uv
UV=$("$PIP_PY" -c "import sysconfig,os;print(os.path.join(sysconfig.get_path('scripts','posix_user'),'uv'))")
[ -x "$UV" ] || UV=uv

"$UV" python install 3.11
"$UV" venv --python 3.11 .venv311
PY=.venv311/bin/python

"$UV" pip install --python "$PY" -r requirements.txt
"$UV" pip install --python "$PY" "chronos-forecasting>=2.0" "timesfm[torch]" openpyxl
"$UV" pip install --python "$PY" "jax[cpu]==0.4.30" "numpy<2"
"$UV" pip install --python "$PY" --no-deps \
  "git+https://github.com/time-series-foundation-models/lag-llama.git"

if [ "$(uname)" = "Darwin" ]; then
  SITE=$("$PY" -c "import sklearn,os;print(os.path.dirname(os.path.dirname(sklearn.__file__)))")
  if ! "$PY" -c "import xgboost" 2>/dev/null; then
    install_name_tool -change @rpath/libomp.dylib \
      "$SITE/sklearn/.dylibs/libomp.dylib" "$SITE/xgboost/lib/libxgboost.dylib"
    codesign --force --sign - "$SITE/xgboost/lib/libxgboost.dylib" 2>/dev/null || true
  fi
fi

"$PY" -c "import chronos, timesfm, xgboost, gluonts, jax; print('environment OK')"

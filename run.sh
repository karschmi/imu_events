#!/usr/bin/env bash
#
# Run the IMU event pipeline end to end:
#
#   1. src/align.py  raw LPS + IMU exports   -> one aligned CSV per session
#   2. src/data.py   aligned CSVs            -> npz training windows
#   3. src/train.py  npz windows             -> runs/<config>_<timestamp>/model.pt
#   4. src/eval.py   that model              -> runs/<config>_<timestamp>/test_metrics.json
#
# The steps take no arguments: every knob is a field of the pydantic settings
# in the config/ package and is read from the environment through its alias.
# This script only picks the interpreter, mints a shared run folder and calls
# the steps in order - which is why it, too, is configured by the environment.
#
#   IMU_CONFIG     named preset in config/presets.py         (default: prezi_600)
#   IMU_STEPS      which steps to run                       (default: align,data,train,eval)
#   IMU_SESSIONS   sessions, overriding the config          e.g. "1 2 3"
#   IMU_DEVICE     auto, cpu, cuda or mps                   (default: auto)
#   IMU_RUN_DIR    run folder shared by train and eval      (default: minted below)
#   IMU_THRESHOLD  eval decision threshold                  (default: 0.5)
#   IMU_OVERWRITE  1 to re-align existing merged CSVs       (default: 0)
#   IMU_MAKE_ZIP   0 to skip zipping the npz folder         (default: 1)
#   PYTHON         interpreter to use instead of poetry run python
#
# Anything else in the settings works the same way, nested sections included:
#   IMU_HYPERPARAMS__EPOCHS=1   IMU_NPZ__WIN_SIZE=300   IMU_TRAIN_SPLIT__TEST_SESS="[4]"
#
# Usage
#   ./run.sh                                                   # all four steps
#   IMU_CONFIG=prezi_300 ./run.sh                              # a different config
#   IMU_STEPS=train,eval ./run.sh                              # only part of the pipeline
#   IMU_SESSIONS="1 2 3" IMU_HYPERPARAMS__EPOCHS=1 ./run.sh    # quick smoke test
#   IMU_RUN_DIR=runs/prezi_600_x IMU_STEPS=eval ./run.sh
#
# To see the settings an environment produces, print them:
#   python -c "from config import load_settings; print(load_settings().model_dump_json(indent=2))"
#
set -euo pipefail

cd "$(dirname "$0")"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    # The header comment above is the help text.
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
    exit 0
fi
if [[ $# -gt 0 ]]; then
    echo "run.sh takes no arguments - set IMU_* environment variables instead." >&2
    echo "Try: ./run.sh --help" >&2
    exit 1
fi

export IMU_CONFIG="${IMU_CONFIG:-prezi_600}"
STEPS="${IMU_STEPS:-align,data,train,eval}"

# `poetry run python`, unless we are already inside the project venv or poetry
# is not installed. Override with PYTHON=/path/to/python.
if [[ -n "${PYTHON:-}" ]]; then
    PY=("$PYTHON")
elif [[ -n "${VIRTUAL_ENV:-}" ]] || ! command -v poetry >/dev/null 2>&1; then
    PY=(python)
else
    PY=(poetry run python)
fi

# Steps are selected by name so a failed run can be resumed where it stopped.
has_step() { [[ ",${STEPS}," == *",$1,"* ]]; }

# Both train and eval need to agree on the run folder; mint one if not given.
# With only eval selected and no IMU_RUN_DIR, eval.py falls back to the newest run.
if [[ -z "${IMU_RUN_DIR:-}" ]] && has_step train; then
    export IMU_RUN_DIR="runs/${IMU_CONFIG}_$(date +%Y%m%d_%H%M%S)"
fi

started=$(date +%s)
echo "[run.sh] config  : ${IMU_CONFIG}"
echo "[run.sh] steps   : ${STEPS}"
echo "[run.sh] run dir : ${IMU_RUN_DIR:-<newest matching run>}"

if has_step align; then
    echo "[run.sh] === step 1/4: align ==="
    "${PY[@]}" src/align.py
fi

if has_step data; then
    echo "[run.sh] === step 2/4: data ==="
    "${PY[@]}" src/data.py
fi

if has_step train; then
    echo "[run.sh] === step 3/4: train ==="
    "${PY[@]}" src/train.py
fi

if has_step eval; then
    echo "[run.sh] === step 4/4: eval ==="
    "${PY[@]}" src/eval.py
fi

echo "[run.sh] done in $(( $(date +%s) - started ))s"

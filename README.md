# Installation
## 1. Install Python 3.12

Any Python 3.12+ works (the project requires `^3.12`; see `.python-version`).

### 🔸 macOS (Homebrew)

```bash
brew install python@3.12
```

### 🔸 Linux (Debian/Ubuntu)

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv
```

### 🔸 Windows

Download Python 3.12 from [python.org](https://www.python.org/downloads/) and
check "Add python.exe to PATH", or use the `py` launcher:

```powershell
py -3.12 --version
```

---

## 2. Clone the repository

```bash
git clone https://github.com/your-org/your-repo.git
cd your-repo
```

---

## 3. Create a virtual environment and install dependencies

```bash
# macOS / Linux
python3.12 -m venv .venv
source .venv/bin/activate

# Windows (Git Bash)
py -3.12 -m venv .venv
source .venv/Scripts/activate

# Windows (PowerShell)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

Then, with the venv activated:

```bash
pip install -r requirements.txt
```

`requirements.txt` mirrors the dependencies in `pyproject.toml`; regenerate it
after changing `pyproject.toml`.

---

## 4. Add the Jupyter kernel

```bash
python -m ipykernel install --user --name your-project-name --display-name "Python (.venv)"
```

---

## 5. Open in VS Code

* Open any `.ipynb` notebook
* In the kernel picker (top right), select:

  ```
  Python (.venv)
  ```
* Or: `Cmd+Shift+P` → **"Python: Select Interpreter"** → pick:

  ```
  .venv/bin/python        # macOS / Linux
  .venv\Scripts\python.exe  # Windows
  ```
---

# Running the pipeline

The pipeline is four scripts under `src/`, one per step, plus `run.sh` which
calls them in order. None of them takes command line arguments: every knob is a
field of the pydantic settings in `config/` and is read from the environment
through its alias. Paths are anchored to the repo root, so the scripts work
from any directory.

Activate the venv first, then:

```bash
IMU_CONFIG=prezi_600 ./run.sh
```

## The four steps

| Step | Script | Input | Output |
|---|---|---|---|
| 1 | `src/align.py` | `data/raw/hockey/Practice_<s>/` | `data/events_merged_aligned/merged_data_<s>.csv` |
| 2 | `src/data.py` | the aligned CSVs | `data/prezi/npz/w<win>_res<res>_ratio<ratio>/` |
| 3 | `src/train.py` | the npz windows | `runs/<config>_<timestamp>/` - `model.pt`, `history.json`, `config.yaml` |
| 4 | `src/eval.py` | that run folder | `runs/<config>_<timestamp>/test_metrics.json` |

**align** merges the inertial (IMU) and position (LPS) export of each session
on timestamp, player and session, then derives the aligned acceleration,
deceleration and sprint event flags from the LPS signals. It skips sessions
whose `merged_data_<s>.csv` already exists; set `IMU_OVERWRITE=1` to rebuild
them.

**data** cuts the merged sessions into fixed-length windows and writes them as
npz shards. The test session gets strided windows per player, the validation
session strided windows in one pass, and the training sessions oversampled
event windows plus a matched draw of non-events.

**train** fits the CNN on the training sessions and validates after every
epoch, stopping early on the metric named by the config. It never touches the
test session.

**eval** loads a run's checkpoint and scores it on the held-out test session,
writing per-label precision, recall, f1 and confusion matrices. With no
`IMU_RUN_DIR` it evaluates the newest finished run for the config.

Each script can also be run on its own:

```bash
IMU_CONFIG=prezi_600 python src/align.py
IMU_CONFIG=prezi_600 python src/data.py
IMU_CONFIG=prezi_600 python src/train.py
IMU_CONFIG=prezi_600 python src/eval.py
```

`run.sh` mints one `runs/<config>_<timestamp>/` folder and exports it as
`IMU_RUN_DIR` for both train and eval, so the metrics always land next to the
model that produced them.

## Smoke test first

The full run processes ~19 GB of raw sensor data and writes tens of GB of
windows. To check the wiring end to end in a few minutes:

```bash
IMU_SESSIONS="1 2 3" IMU_HYPERPARAMS__EPOCHS=1 IMU_MAKE_ZIP=0 ./run.sh
```

If the npz windows for your config already exist, skip straight to training:

```bash
IMU_STEPS=train,eval IMU_HYPERPARAMS__EPOCHS=1 ./run.sh
```

## Settings

Everything is pydantic `BaseSettings`, in the [`config/`](config) package - one
module per stage, with `config/__init__.py` collecting them:

| Module | Holds |
|---|---|
| [`config/base.py`](config/base.py) | the paths, the validators and `ConfigBase`: the alias scheme, the preset source, and the fields no single stage owns (`config`, `sessions`, `base_dir`, `steps`) |
| [`config/presets.py`](config/presets.py) | `PRESETS` - the named configs `IMU_CONFIG` selects from |
| [`config/data.py`](config/data.py) | `NpzConfig` (the `npz:` section) and `DataConfig` - align and data: `raw_dir`, `overwrite`, `make_zip`, `npz_dir` |
| [`config/train.py`](config/train.py) | `TrainSplitConfig`, `Hyperparams`, `LossConfig` and `TrainConfig` - the fit, plus `device` and `run_dir` |
| [`config/eval.py`](config/eval.py) | `EvalConfig` - the train stage plus the decision threshold |
| [`config/__init__.py`](config/__init__.py) | `Settings`, the union of all three, and `load_settings()` |

Each stage config stands on its own, so a notebook can load just the data stage
with `load_settings(model=DataConfig)`. The pipeline steps load `Settings`,
because each of them reads across stages: data needs the split to know which
session is held out, eval needs the fit to rebuild the model.

Each field carries the alias it is read from, so a run is fully described by
the environment it runs in. Values are resolved highest priority first:

1. keyword arguments to `Settings(...)` - for notebooks and tests
2. environment variables, by alias
3. a `.env` file in the repo root, same names
4. the preset named by `IMU_CONFIG` (`config/presets.py`), or a run's `config.json` snapshot
5. the defaults in the stage modules

The aliases that used to be `run.sh` flags:

| Alias | Effect |
|---|---|
| `IMU_CONFIG` | preset in `config/presets.py` or a run's `config.json` (default `prezi_600`) |
| `IMU_STEPS` | which steps `run.sh` runs (default `align,data,train,eval`) |
| `IMU_SESSIONS` | override the sessions listed in the config, e.g. `"1 2 3"` |
| `IMU_DEVICE` | `auto` (default), `cpu`, `cuda` or `mps` |
| `IMU_RUN_DIR` | reuse an existing run folder instead of minting one |
| `IMU_THRESHOLD` | decision threshold for eval (default `0.5`) |
| `IMU_MAKE_ZIP` | `0` skips zipping the npz folder (it exists only for Kaggle upload) |
| `IMU_OVERWRITE` | `1` re-aligns sessions that already have a merged CSV |

Every other setting works the same way, nested sections included: a section
such as `hyperparams.epochs` is `IMU_HYPERPARAMS__EPOCHS`, `npz.win_size` is
`IMU_NPZ__WIN_SIZE`, and list or dict values are given as JSON
(`IMU_TRAIN_SPLIT__TEST_SESS="[4]"`). Sessions also accept a plain
space- or comma-separated string.

To see what the current environment produces, print the resolved settings:

```bash
python -c "from config import load_settings; print(load_settings().model_dump_json(indent=2))"
```

`run.sh` uses plain `python` when the venv is activated (or poetry is not
installed). Set `PYTHON=/path/to/python` to pick an interpreter yourself.

## Configs

`config/presets.py` holds one preset per window size (`prezi_100` ...
`prezi_1100`), each overriding only what differs from the defaults in the stage
modules - window size, and for `prezi_600_new` also resampling and the
non-event cap. `Settings` validates the merged result on load, so a typo or
an out-of-range value fails immediately instead of mid-run. The npz folder
name is derived from `win_size`, `resamples_per_event` and `ratio_event`, so
changing any of those produces a separate dataset rather than overwriting the
previous one. Train saves the resolved settings as `config.json` in the run
folder, and eval re-reads that snapshot, so a run is always scored with the
settings it was trained with.

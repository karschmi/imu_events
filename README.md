# Installation
## 1. ✅ Install Python 3.12 with pyenv

### 🔸 macOS (Homebrew)

```bash
brew update
brew install pyenv

# Enable pyenv in shell
echo 'eval "$(pyenv init --path)"' >> ~/.zprofile
echo 'eval "$(pyenv init -)"' >> ~/.zshrc
source ~/.zshrc

# Install Python 3.12
pyenv install 3.12.10
pyenv local 3.12.10
```

---

### 🔸 Linux (Debian/Ubuntu)

```bash
# Install build dependencies
sudo apt update
sudo apt install -y make build-essential libssl-dev zlib1g-dev \
  libbz2-dev libreadline-dev libsqlite3-dev curl libncursesw5-dev \
  xz-utils tk-dev libxml2-dev libxmlsec1-dev libffi-dev liblzma-dev

# Install pyenv
curl https://pyenv.run | bash

# Enable pyenv in shell (add these to ~/.bashrc or ~/.zshrc)
export PATH="$HOME/.pyenv/bin:$PATH"
eval "$(pyenv init --path)"
eval "$(pyenv init -)"
source ~/.bashrc

# Install Python 3.12
pyenv install 3.12.10
pyenv local 3.12.10
```

---

### 🔸 Windows (via pyenv-win)

```powershell
# In PowerShell (Admin)
Invoke-WebRequest -UseBasicParsing https://pyenv.run | Invoke-Expression

# Restart terminal, then run:
pyenv install 3.12.10
pyenv local 3.12.10
```

---

## 2. 📦 Install Poetry via pipx (recommended)

### 🔹 Install pipx (if needed)

```bash
python3 -m pip install --user pipx
python3 -m pipx ensurepath
```

> 💡 Restart your shell afterward if `pipx` isn't found.

### 🔹 Install Poetry

```bash
pipx install poetry
```

---

## 3. 📁 Clone the repository

```bash
git clone https://github.com/your-org/your-repo.git
cd your-repo
```

---

## 4. ⚙️ Configure Poetry

```bash
# Use local .venv folder inside the project
poetry config virtualenvs.in-project true

# Use the Python 3.12 version installed by pyenv
poetry env use $(pyenv which python)

# Install dependencies
poetry install
```

---

## 5. 📓 Add the Jupyter kernel

```bash
poetry run python -m ipykernel install --user --name your-project-name --display-name "Python (Poetry - your-project-name)"
```

---

## 6. 🧠 Open in VS Code

* Open any `.ipynb` notebook
* In the kernel picker (top right), select:

  ```
  Python (Poetry - your-project-name)
  ```
* Or: `Cmd+Shift+P` → **"Python: Select Interpreter"** → pick:

  ```
  .venv/bin/python
  ```
---

# Running the pipeline

Everything runs through `src/run.py`. Paths inside the YAML configs are
re-anchored to the repo root, so you can call it from any directory.

```bash
poetry run python src/run.py all --config prezi_600
```

## The three stages

| Stage | Input | Output |
|---|---|---|
| `extract` | `data/raw/hockey/Practice_<s>/` | `data/events_merged_aligned/merged_data_<s>.csv` |
| `npz` | the merged CSVs | `data/prezi/npz/w<win>_res<res>_ratio<ratio>/` |
| `train` | the npz windows | `runs/<config>_<timestamp>/` — `model.pt`, `history.json`, `test_metrics.json` |

Run them together with `all`, or one at a time:

```bash
poetry run python src/run.py extract --config prezi_600
poetry run python src/run.py npz     --config prezi_600
poetry run python src/run.py train   --config prezi_600
```

`extract` skips sessions whose `merged_data_<s>.csv` already exists; pass
`--overwrite` to rebuild them.

## Smoke test first

The full run processes ~19 GB of raw sensor data and writes tens of GB of
windows. To check the wiring end to end in a few minutes:

```bash
poetry run python src/run.py all --config prezi_600 --sessions 1 2 3 --epochs 1 --no-zip
```

If the npz windows for your config already exist, skip straight to training:

```bash
poetry run python src/run.py train --config prezi_600 --epochs 1
```

## Useful flags

| Flag | Effect |
|---|---|
| `--config NAME` | config in `data/prezi/cfgs_yaml` or a path (default `prezi_600`) |
| `--sessions 1 2 3` | override the sessions listed in the config |
| `--epochs N` | override `hyperparams.epochs` |
| `--device cpu\|cuda\|mps` | default `auto` |
| `--no-zip` | skip zipping the npz folder (it exists only for Kaggle upload) |
| `--overwrite` | re-extract sessions that already have a merged CSV |
| `--wandb` | log to Weights & Biases (run `wandb login` first; off by default) |
| `--event-detection` | run event-level detection after testing (needs the merged CSVs) |

## Configs

`data/prezi/cfgs_yaml/` holds one config per window size (`prezi_100` …
`prezi_1100`). A config sets the window size, resampling, event/non-event
ratio, feature columns, target events, the session split (`test_sess`,
`val_sess`) and the hyperparameters. The npz folder name is derived from
`win_size`, `resamples_per_event` and `ratio_event`, so changing any of those
produces a separate dataset rather than overwriting the previous one.

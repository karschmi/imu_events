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
#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$package_dir"

if [[ ! -x .venv/bin/python ]]; then
  if [[ "$(uname -s)" == "Darwin" ]]; then
    conda_exe="${CONDA_EXE:-}"
    if [[ -z "$conda_exe" ]]; then
      conda_exe="$(command -v conda || true)"
    fi
    if [[ -z "$conda_exe" ]]; then
      for candidate in "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda"; do
        if [[ -x "$candidate" ]]; then conda_exe="$candidate"; break; fi
      done
    fi
    if [[ -z "$conda_exe" ]]; then
      echo 'macOS FST setup requires Miniforge/conda. Install Miniforge, then rerun ./setup.sh.' >&2
      exit 1
    fi
    # NeMo pins Pynini, whose native macOS binaries are supplied by conda-forge.
    # Keep the runtime inside this package, then expose it to a normal venv.
    if [[ ! -x .runtime/bin/python ]]; then
      "$conda_exe" create --yes --prefix "$package_dir/.runtime" --override-channels \
        --channel conda-forge python=3.11 pynini=2.1.6.post1 pip
    fi
    .runtime/bin/python -m venv --system-site-packages .venv
  else
    "${PYTHON:-python3.11}" -m venv .venv
  fi
fi
if [[ -f requirements.lock.txt ]]; then
  .venv/bin/python -m pip install -r requirements.lock.txt
  .venv/bin/python -m pip install -e . --no-deps
else
  .venv/bin/python -m pip install -e '.[dev]'
fi
.venv/bin/crows-multilingual doctor
echo 'Ready. Run: source .venv/bin/activate'

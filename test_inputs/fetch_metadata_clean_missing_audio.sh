#!/usr/bin/env bash
# Usage: ./test_inputs/fetch_metadata_clean_missing_audio.sh /path/to/<user_id>
# Copies the input into tests/<user_id>, exports metadata, removes incomplete copies.
# Original input audio is preserved. Existing destinations are rejected.
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -ne 1 ]]; then
  echo "Usage: $0 /path/to/<user_id>" >&2
  exit 2
fi
python_exe="${PYTHON:-$repo_dir/.venv/bin/python}"
if [[ ! -x "$python_exe" ]] && ! command -v "$python_exe" >/dev/null; then
  echo 'Python unavailable. Run ./setup.sh or set PYTHON.' >&2
  exit 1
fi
command -v psql >/dev/null || { echo 'Install PostgreSQL client psql first.' >&2; exit 1; }
"$python_exe" - "$repo_dir" "$1" <<'PY'
import json
import shutil
import sys
from pathlib import Path
from uuid import UUID

repo = Path(sys.argv[1])
source = Path(sys.argv[2]).expanduser().resolve(strict=True)
UUID(source.name)
if not source.is_dir() or not (source / 'seed').is_dir():
    raise SystemExit('Input must be a user directory with a seed/ directory')
target = repo / 'tests' / source.name
if target.exists():
    raise SystemExit(f'Destination already exists: {target}; use the exporter --clean-missing to refresh it')
sys.path.insert(0, str(repo / 'tools'))
from export_test_references import export

shutil.copytree(source, target, ignore=shutil.ignore_patterns('.DS_Store', '*_processed.wav'))
count = export(target, clean_missing=True)
report = json.loads((target / 'metadata_cleanup_report.json').read_text())
print(f"Retained {count}; removed {report['removed']} incomplete recording folders")
print(f'Fixtures: {target}')
PY

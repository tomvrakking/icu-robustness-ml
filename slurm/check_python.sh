#!/bin/bash
# Stops with a clear message if the Python of the jobs is older than pyproject's
# requires-python (an old .venv would otherwise fail later, inside a queued job).
#   bash slurm/check_python.sh [python] [pyproject]    defaults: .venv/bin/python, pyproject.toml
root="$(cd "$(dirname "$0")/.." && pwd)"
py="${1:-$root/.venv/bin/python}"
pyproject="${2:-$root/pyproject.toml}"
need=$(sed -n 's/^requires-python *= *">=\([0-9.]*\)".*/\1/p' "$pyproject")
if [ ! -x "$py" ]; then
    echo "no Python at $py: create .venv first (docs/cluster.md)" >&2
    exit 1
fi
"$py" - "$need" <<'EOF'
import sys
need = tuple(int(x) for x in sys.argv[1].split("."))
if sys.version_info[:len(need)] < need:
    sys.exit(f"the repo needs Python {sys.argv[1]} or newer, this one is "
             f"{sys.version.split()[0]} ({sys.executable}): rebuild .venv with a newer "
             "Python (docs/cluster.md)")
EOF

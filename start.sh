#!/usr/bin/env sh
# SlenderEngine Linux / macOS bootstrapper.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$ROOT"

on_error() {
    code=$?
    if [ "$code" -ne 0 ]; then
        echo "SlenderEngine setup failed (exit code $code)." >&2
        echo "You can still run: python3 tools/slender_setup.py --plain" >&2
    fi
}
trap on_error EXIT

MODE="--tui"
if [ ! -t 0 ] || [ ! -t 1 ] || [ -z "${TERM:-}" ]; then
    MODE="--plain"
fi

PYTHON=""
for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then
        if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
            PYTHON=$(command -v "$cand")
            break
        fi
    fi
done

UV=""
if command -v uv >/dev/null 2>&1; then
    UV=$(command -v uv)
fi

if [ ! -x "$ROOT/.venv/bin/python" ]; then
    if [ -n "$UV" ]; then
        echo "Creating repo-local .venv with uv..."
        if [ -n "$PYTHON" ]; then
            "$UV" venv "$ROOT/.venv" --python "$PYTHON"
        else
            "$UV" venv "$ROOT/.venv"
        fi
    elif [ -n "$PYTHON" ]; then
        echo "Creating repo-local .venv with $PYTHON..."
        "$PYTHON" -m venv "$ROOT/.venv"
    else
        echo "Python 3.10+ (or uv) is required. Install Python 3 and run ./start.sh again." >&2
        exit 1
    fi
fi

VENV_PY="$ROOT/.venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
    echo "Could not create .venv/bin/python." >&2
    exit 1
fi

echo "Installing optional setup UI dependencies into .venv..."
if [ -n "$UV" ]; then
    if ! "$UV" pip install --python "$VENV_PY" -r "$ROOT/tools/requirements-setup.txt"; then
        echo "Dependency install failed; continuing with the --plain fallback." >&2
        MODE="--plain"
    fi
else
    if ! "$VENV_PY" -m pip install --upgrade pip || ! "$VENV_PY" -m pip install -r "$ROOT/tools/requirements-setup.txt"; then
        echo "Dependency install failed; continuing with the --plain fallback." >&2
        MODE="--plain"
    fi
fi

echo "Launching SlenderEngine setup..."
exec "$VENV_PY" "$ROOT/tools/slender_setup.py" $MODE "$@"

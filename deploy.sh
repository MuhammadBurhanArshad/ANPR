#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_DIR="$SCRIPT_DIR/scripts/deploy"
DEPLOY_SCRIPT="$DEPLOY_DIR/deploy.py"
ENV_FILE="$DEPLOY_DIR/.env.deploy"
ENV_EXAMPLE="$DEPLOY_DIR/.env.deploy.example"

echo "========================================================"
echo "          🚀 ANPR Alwaysdata Deployment                 "
echo "========================================================"

if [ ! -f "$ENV_FILE" ]; then
  echo "❌ Error: Configuration file 'scripts/deploy/.env.deploy' not found."
  echo "💡 Copy the example file and fill in your Alwaysdata credentials:"
  echo "   cp $ENV_EXAMPLE $ENV_FILE"
  exit 1
fi

# Prefer local virtualenv python if available, otherwise fall back to python3
PYTHON_BIN="python3"
if [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
  PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
elif [ -x "$SCRIPT_DIR/venv/bin/python" ]; then
  PYTHON_BIN="$SCRIPT_DIR/venv/bin/python"
fi

if ! command -v "$PYTHON_BIN" &>/dev/null; then
  echo "❌ Error: '$PYTHON_BIN' not found."
  exit 1
fi

if ! "$PYTHON_BIN" -c "import paramiko" &>/dev/null; then
  echo "❌ Error: Python package 'paramiko' is required for SFTP/SSH deployment."
  echo "💡 Install it with: $PYTHON_BIN -m pip install paramiko"
  exit 1
fi

exec "$PYTHON_BIN" "$DEPLOY_SCRIPT" "$@"

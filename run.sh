#!/usr/bin/env sh
set -eu
DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
export VOICE_MCP_AUDIO_ROOT="${VOICE_MCP_AUDIO_ROOT:-${DRUMSMCP_AUDIO_ROOT:-$HOME/Bitwig Studio/Projects/New 1/recordings}}"
export VOICE_MCP_DSP_WORK_DIR="${VOICE_MCP_DSP_WORK_DIR:-${DRUMSMCP_DSP_WORK_DIR:-/tmp/drumsmcp-dsp}}"
export VOICE_MCP_BASE_URL="${VOICE_MCP_BASE_URL:-${DRUMSMCP_BASE_URL:-http://127.0.0.1:8182}}"
exec "$DIR/.venv/bin/python" "$DIR/server.py"

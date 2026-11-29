#!/bin/bash
# Reads both API keys from 1Password, then runs the arena. Keys are never printed.
# Optional Grok model override:
#   PROMPT_ARENA_MODEL=grok-4.3 ./op-arena.sh
#   ./op-arena.sh --model grok-4.3
cd "$(dirname "$0")" || exit 1

XAI_API_KEY="$(op read "op://Personal/xAI API Key/credential")" || {
  echo "OP_READ_FAILED: could not read the xAI API Key item from 1Password. Run: eval \$(op signin)" >&2
  exit 1
}
GOOGLE_API_KEY="$(op read "op://Personal/Google API Key/credential")" || {
  echo "OP_READ_FAILED: could not read the Google API Key item from 1Password. Run: eval \$(op signin)" >&2
  exit 1
}
export XAI_API_KEY GOOGLE_API_KEY
if [ -n "${PROMPT_ARENA_MODEL:-}" ]; then
  export PROMPT_ARENA_MODEL
fi

exec .venv/bin/python arena.py "$@"

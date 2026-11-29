#!/bin/bash
# Reads the xAI key from 1Password, then runs the synthetic ticket scripts.
# The key is never printed. Pass "once" for a single ticket; the default is the 2x2 experiment.
# Model override (either form):
#   PROMPT_ARENA_MODEL=grok-4.3 ./op-ticket.sh
#   ./op-ticket.sh --model grok-4.3
#   ./op-ticket.sh once --model grok-4.3
cd "$(dirname "$0")" || exit 1

XAI_API_KEY="$(op read "op://Personal/xAI API Key/credential")" || {
  echo "OP_READ_FAILED: could not read the xAI API Key item from 1Password. Run: eval \$(op signin)" >&2
  exit 1
}
export XAI_API_KEY
if [ -n "${PROMPT_ARENA_MODEL:-}" ]; then
  export PROMPT_ARENA_MODEL
fi

script="ticket_experiment.py"
if [ "${1:-}" = "once" ]; then
  script="ticket_json.py"
  shift
elif [ "${1:-}" = "experiment" ]; then
  shift
fi

exec .venv/bin/python "$script" "$@"

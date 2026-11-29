"""Which Grok model the scripts call, and how a 404 is recognized.

ticket_json.py, ticket_experiment.py, patterns_experiment.py, arena.py, and json_demo.py all use this
so a retired model id is changed in one place. Prices for the default model
live next to the cost math in ticket_json.TOKEN_PRICES_USD_PER_MILLION.
"""

import os

# Cheap, fast chat model on the current xAI text list. It does not spend
# tokens on reasoning, and it accepts a system prompt and a temperature.
# Model card: https://docs.x.ai/developers/models/grok-4.20-non-reasoning
# Alias also accepted by the API: grok-4.20-non-reasoning
DEFAULT_MODEL = "grok-4.20-0309-non-reasoning"
MODEL_ENV = "PROMPT_ARENA_MODEL"


def resolve_model(explicit: str | None = None) -> str:
    """Flag value wins, then PROMPT_ARENA_MODEL, then DEFAULT_MODEL."""
    if explicit is not None and explicit.strip():
        return explicit.strip()
    env = (os.environ.get(MODEL_ENV) or "").strip()
    if env:
        return env
    return DEFAULT_MODEL


def is_model_not_found(exc: BaseException) -> bool:
    """True when the API says this model id is not served (HTTP 404)."""
    status = getattr(exc, "status_code", None)
    if status == 404:
        return True
    return type(exc).__name__ == "NotFoundError"


def model_not_found_reason(model: str) -> str:
    """Plain-language cause: which id was tried, and how to pick another."""
    return (
        f"the xAI API returned 404 for model {model}. "
        "That name is not available for this key. "
        f"Override it with --model <model-id> or set {MODEL_ENV}. "
        f"The built-in default is {DEFAULT_MODEL}. "
        "Model ids are listed at https://docs.x.ai/developers/models."
    )

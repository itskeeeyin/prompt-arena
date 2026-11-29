"""Classify one synthetic support ticket as JSON, then log tokens, latency, and cost.

Week 2 of the LLM-basics project. The JSON parser is json_demo.parse_json_object
(it already strips ```json fences). The model, base URL, and prices are the
Grok setup from arena.py.
"""

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

from json_demo import parse_json_object
from model_choice import (
    DEFAULT_MODEL,
    MODEL_ENV,
    is_model_not_found,
    model_not_found_reason,
    resolve_model,
)

XAI_BASE_URL = "https://api.x.ai/v1"
MODEL = DEFAULT_MODEL
KEY_NAME = "XAI_API_KEY"
REQUEST_TIMEOUT_SECONDS = 60
DEFAULT_BUDGET_USD = 0.50
DEFAULT_LOG_PATH = Path(__file__).resolve().parent / "runs" / "calls.jsonl"
MAX_RAW_CHARS = 2000
SAMPLE_ID = "synthetic-settings-crash"

# USD per 1,000,000 tokens for grok-4.20-0309-non-reasoning (DEFAULT_MODEL),
# short-context rates, meaning a prompt under 200,000 tokens.
# Source: the pricing table on the model card
# https://docs.x.ai/developers/models/grok-4.20-non-reasoning
# (Input $1.25, Output $2.50). The same two numbers are on
# https://docs.x.ai/developers/pricing. Cached input ($0.20) and the
# long-context rates ($2.50 input / $5.00 output once the prompt reaches
# 200k tokens) are not applied. These calls are a few hundred tokens.
# Prices change — check those pages before a real budget.
TOKEN_PRICES_USD_PER_MILLION = {
    "input": 1.25,
    "output": 2.50,
}

SEVERITIES = ("low", "medium", "high", "critical")
CATEGORIES = ("bug", "billing", "account", "how_to", "other")
FIELDS = ("severity", "category", "summary", "next_step")

SYNTHETIC_TICKET = (
    "Synthetic support ticket (practice data, not a real customer).\n"
    "Subject: Mobile app closes when Settings is opened\n"
    "Details: Every tap on Settings closes the app. It started after yesterday's "
    "update. Other screens still open. Device: Android phone. App version: 4.2.1."
)

JSON_INSTRUCTIONS = (
    "Reply with one JSON object and nothing else. "
    "No markdown fences and no explanation. "
    "Use exactly these fields: "
    "severity (one of low, medium, high, critical), "
    "category (one of bug, billing, account, how_to, other), "
    "summary (one short sentence), "
    "next_step (one short sentence describing what to do next)."
)

SYSTEM_PROMPT = (
    "You triage synthetic software support tickets for a practice exercise. "
    "There is no real customer. " + JSON_INSTRUCTIONS
)


def format_usd(amount: float) -> str:
    """Print a dollar amount without trailing zeros, keeping at least cents."""
    text = f"{amount:.6f}".rstrip("0").rstrip(".")
    if "." not in text:
        return f"${text}.00"
    dollars, cents = text.split(".", 1)
    if len(cents) < 2:
        cents = cents.ljust(2, "0")
    return f"${dollars}.{cents}"


class TicketError(Exception):
    """An expected failure. The message names the class and the cause."""

    def __str__(self) -> str:
        return f"{type(self).__name__}: {self.args[0]}"


class MissingApiKey(TicketError):
    def __init__(self, key_name: str = KEY_NAME) -> None:
        super().__init__(
            f"{key_name} is not set. Export it in this terminal, or run ./op-ticket.sh "
            "so 1Password can load it, then run the script again."
        )


class ModelCallFailed(TicketError):
    def __init__(self, detail: str, model: str | None = None) -> None:
        chosen = (model or DEFAULT_MODEL).strip() or DEFAULT_MODEL
        super().__init__(
            f"the call to {chosen} did not return a usable reply ({detail}). "
            "Check the network, the API key, and that this model name is still available."
        )


class ModelNotFound(TicketError):
    def __init__(self, model: str) -> None:
        super().__init__(model_not_found_reason(model))


class InvalidJsonOutput(TicketError):
    def __init__(self, detail: str) -> None:
        super().__init__(
            f"the reply is not a JSON object ({detail}). The raw reply is in the JSONL log."
        )


class SchemaMismatch(TicketError):
    def __init__(self, detail: str) -> None:
        super().__init__(
            "the reply is JSON, but it does not match the ticket schema "
            f"({detail}). Required fields: {', '.join(FIELDS)}."
        )


class BudgetExceeded(TicketError):
    def __init__(self, spent_usd: float, cap_usd: float, *, already_at_cap: bool) -> None:
        spent = format_usd(spent_usd)
        cap = format_usd(cap_usd)
        if already_at_cap:
            why = f"estimated spend is already {spent}, which has reached the {cap} cap"
        else:
            why = f"this call brought estimated spend to {spent}, past the {cap} cap"
        super().__init__(f"{why}. The run stopped so it cannot spend more.")


@dataclass
class Budget:
    """Running estimated spend for one process. Crossing the cap stops the run."""

    cap_usd: float = DEFAULT_BUDGET_USD
    spent_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.cap_usd < 0:
            raise ValueError(f"the budget cap must be >= 0 (got {self.cap_usd})")
        if self.spent_usd < 0:
            raise ValueError(f"spent_usd must be >= 0 (got {self.spent_usd})")

    def ensure_can_call(self) -> None:
        """Raise before a new request once spend has already reached the cap."""
        if self.spent_usd >= self.cap_usd:
            raise BudgetExceeded(self.spent_usd, self.cap_usd, already_at_cap=True)

    def charge(self, cost_usd: float) -> None:
        """Add one call's estimated cost. Raise if that call crossed the cap.

        The call has already happened, so the cost is counted and then the run stops.
        """
        if isinstance(cost_usd, bool) or not isinstance(cost_usd, (int, float)):
            raise ValueError("cost_usd must be a number")
        if cost_usd < 0:
            raise ValueError(f"cost_usd must be >= 0 (got {cost_usd})")
        self.spent_usd += float(cost_usd)
        if self.spent_usd > self.cap_usd:
            raise BudgetExceeded(self.spent_usd, self.cap_usd, already_at_cap=False)


@dataclass
class CallOutcome:
    record: dict
    error: TicketError | None


@dataclass
class ChatMeasurement:
    """One chat call after the budget check, before any log line is written."""

    model: str
    raw: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: int
    cost_usd: float | None
    ticket: dict | None
    error: TicketError | None
    error_text: str | None
    valid: bool


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Estimated USD for one call.

    Same formula as arena.estimate_cost:
    (input_tokens * input_price + output_tokens * output_price) / 1_000_000.
    """
    if isinstance(input_tokens, bool) or isinstance(output_tokens, bool):
        raise ValueError("token counts must be integers")
    if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
        raise ValueError("token counts must be integers")
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("token counts cannot be negative")
    prices = TOKEN_PRICES_USD_PER_MILLION
    return (input_tokens * prices["input"] + output_tokens * prices["output"]) / 1_000_000


def redact(text: str) -> str:
    key = (os.environ.get(KEY_NAME) or "").strip()
    if key:
        text = text.replace(key, "[redacted]")
    return text


def call_failure(exc: BaseException, model: str) -> TicketError:
    """Turn a client exception into ModelNotFound or ModelCallFailed."""
    if isinstance(exc, TicketError):
        return exc
    if is_model_not_found(exc):
        return ModelNotFound(model)
    return ModelCallFailed(failure_detail(exc), model=model)


def failure_detail(exc: BaseException) -> str:
    detail = redact(" ".join(str(exc).split()))
    name = type(exc).__name__
    if not detail:
        return name
    if detail.startswith(name):
        return detail
    return f"{name}: {detail}"


def require_key() -> str:
    key = (os.environ.get(KEY_NAME) or "").strip()
    if not key:
        raise MissingApiKey(KEY_NAME)
    return key


def build_messages(ticket_text: str, *, system_prompt: bool) -> list[dict[str, str]]:
    """Put the schema instructions in the system message, or in the user message.

    Both versions ask for the same JSON. The experiment uses that split to see
    what the system role changes. The ticket text is always labeled synthetic.
    """
    user = (
        "This is a synthetic support ticket for practice. It is not a real customer.\n\n"
        + ticket_text.strip()
    )
    if system_prompt:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
    return [{"role": "user", "content": user + "\n\n" + JSON_INSTRUCTIONS}]


def parse_ticket_json(text: str) -> dict:
    """Return a validated ticket dict, or raise InvalidJsonOutput / SchemaMismatch."""
    try:
        data = parse_json_object(text)
    except json.JSONDecodeError:
        raise InvalidJsonOutput("the text is not valid JSON") from None
    except ValueError as exc:
        raise InvalidJsonOutput(str(exc)) from None
    return validate_ticket_schema(data)


def validate_ticket_schema(data: dict) -> dict:
    if not isinstance(data, dict):
        raise SchemaMismatch("the value is not an object")
    missing = [name for name in FIELDS if name not in data]
    if missing:
        raise SchemaMismatch("missing " + ", ".join(missing))
    unexpected = [name for name in data if name not in FIELDS]
    if unexpected:
        raise SchemaMismatch("unexpected field(s): " + ", ".join(sorted(unexpected)))
    return {
        "severity": _enum(data["severity"], "severity", SEVERITIES),
        "category": _enum(data["category"], "category", CATEGORIES),
        "summary": _sentence(data["summary"], "summary"),
        "next_step": _sentence(data["next_step"], "next_step"),
    }


def _enum(value: object, field: str, allowed: tuple[str, ...]) -> str:
    if not isinstance(value, str):
        raise SchemaMismatch(f"{field} must be a string (got {type(value).__name__})")
    cleaned = value.strip().lower()
    if cleaned not in allowed:
        raise SchemaMismatch(
            f"{field} must be one of {', '.join(allowed)} (got {value!r})"
        )
    return cleaned


def _sentence(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise SchemaMismatch(f"{field} must be a string (got {type(value).__name__})")
    cleaned = value.strip()
    if not cleaned:
        raise SchemaMismatch(f"{field} must be a non-empty string")
    return cleaned


def answer_identity(ticket: dict) -> tuple[str, str, str, str]:
    """Same identity means two replies did not really differ.

    Severity and category are already lowercase. Summary and next_step are
    compared with case and extra spaces ignored.
    """

    def norm(text: str) -> str:
        return " ".join(text.lower().split())

    return (
        ticket["severity"],
        ticket["category"],
        norm(ticket["summary"]),
        norm(ticket["next_step"]),
    )


def _token_count(usage: object, *names: str) -> int | None:
    # Same field names arena._count reads from a chat usage object.
    if usage is None:
        return None
    for name in names:
        value = getattr(usage, name, None)
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        return value
    return None


def _message_text(response: object, model: str) -> str:
    choices = getattr(response, "choices", None)
    if not choices:
        raise ModelCallFailed("the response did not include a message", model=model)
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    raise ModelCallFailed(
        f"the message content was {type(content).__name__}, which this script cannot read",
        model=model,
    )


def _usage_tokens(response: object) -> tuple[int | None, int | None]:
    usage = getattr(response, "usage", None)
    return (
        _token_count(usage, "prompt_tokens", "input_tokens"),
        _token_count(usage, "completion_tokens", "output_tokens"),
    )


def _clip(text: str) -> str:
    if len(text) <= MAX_RAW_CHARS:
        return text
    return text[:MAX_RAW_CHARS] + " [truncated]"


def _stamp(when: datetime | None = None) -> str:
    moment = when or datetime.now(timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def log_call(record: dict, path: Path) -> None:
    """Append one JSON object as a single line under runs/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _record(
    *,
    temperature: float,
    system_prompt: bool,
    input_tokens: int | None,
    output_tokens: int | None,
    latency_ms: int,
    cost_usd: float | None,
    valid: bool,
    ticket: dict | None,
    error: str | None,
    raw: str,
    run_id: str,
    model: str,
) -> dict:
    return {
        "cost_usd": cost_usd,
        "data": "synthetic",
        "error": error,
        "input_tokens": input_tokens,
        "latency_ms": latency_ms,
        "logged_at": _stamp(),
        "model": model,
        "output_tokens": output_tokens,
        "price_usd_per_million": {
            "input": TOKEN_PRICES_USD_PER_MILLION["input"],
            "output": TOKEN_PRICES_USD_PER_MILLION["output"],
        },
        "raw": _clip(redact(raw)),
        "run_id": run_id,
        "sample": SAMPLE_ID,
        "system_prompt": system_prompt,
        "temperature": temperature,
        "ticket": ticket,
        "valid": valid,
    }


def measure_chat(
    client,
    budget: Budget,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    model: str | None = None,
) -> ChatMeasurement:
    """Send one chat, validate the ticket JSON, and charge the budget.

    patterns_experiment.py uses this for its own prompts. execute_call uses it
    for the Week 2 ticket, then writes the Week 2 log line.

    Raises BudgetExceeded before the request when spend has already reached the
    cap. A call that itself crosses the cap is charged and returned, with
    BudgetExceeded on the measurement, so the caller can log it.
    """
    budget.ensure_can_call()
    model = resolve_model(model)
    started = time.perf_counter()
    call_error: TicketError | None = None
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=messages,
        )
    except TicketError as exc:
        call_error = exc
        response = None
    except Exception as exc:
        call_error = call_failure(exc, model)
        response = None

    latency_ms = int((time.perf_counter() - started) * 1000)
    raw = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    parsed: dict | None = None
    validation_error: TicketError | None = None
    budget_error: BudgetExceeded | None = None

    if call_error is None:
        try:
            raw = _message_text(response, model)
            input_tokens, output_tokens = _usage_tokens(response)
            if input_tokens is None or output_tokens is None:
                raise ModelCallFailed(
                    "the response did not include input and output token counts, "
                    "so the cost cannot be checked against the budget",
                    model=model,
                )
            cost_usd = estimate_cost_usd(input_tokens, output_tokens)
            try:
                parsed = parse_ticket_json(raw)
            except (InvalidJsonOutput, SchemaMismatch) as exc:
                validation_error = exc
            try:
                budget.charge(cost_usd)
            except BudgetExceeded as exc:
                budget_error = exc
        except TicketError as exc:
            call_error = exc
        except Exception as exc:
            call_error = call_failure(exc, model)

    error = budget_error or call_error or validation_error
    valid = parsed is not None and validation_error is None and call_error is None
    if budget_error is not None and validation_error is not None:
        error_text = f"{validation_error} {budget_error}"
    elif error is not None:
        error_text = str(error)
    else:
        error_text = None
    return ChatMeasurement(
        model=model,
        raw=raw,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        ticket=parsed,
        error=error,
        error_text=error_text,
        valid=valid,
    )


def execute_call(
    client,
    budget: Budget,
    *,
    ticket_text: str = SYNTHETIC_TICKET,
    temperature: float = 0.0,
    system_prompt: bool = True,
    log_path: Path = DEFAULT_LOG_PATH,
    run_id: str | None = None,
    model: str | None = None,
) -> CallOutcome:
    """Send one chat request, validate the JSON, charge the budget, and log the call.

    InvalidJsonOutput and SchemaMismatch are returned on the outcome so a caller
    can keep going. BudgetExceeded, ModelCallFailed, and ModelNotFound are also
    returned after the line is written, except when the cap was already reached:
    then no request is sent and BudgetExceeded is raised.
    """
    run_id = run_id or new_run_id()
    messages = build_messages(ticket_text, system_prompt=system_prompt)
    measured = measure_chat(
        client,
        budget,
        messages,
        temperature=temperature,
        model=model,
    )
    record = _record(
        temperature=temperature,
        system_prompt=system_prompt,
        input_tokens=measured.input_tokens,
        output_tokens=measured.output_tokens,
        latency_ms=measured.latency_ms,
        cost_usd=measured.cost_usd,
        valid=measured.valid,
        ticket=measured.ticket,
        error=measured.error_text,
        raw=measured.raw,
        run_id=run_id,
        model=measured.model,
    )
    log_call(record, log_path)
    return CallOutcome(record=record, error=measured.error)


def classify_ticket(
    client,
    budget: Budget,
    *,
    ticket_text: str = SYNTHETIC_TICKET,
    temperature: float = 0.0,
    system_prompt: bool = True,
    log_path: Path = DEFAULT_LOG_PATH,
    run_id: str | None = None,
    model: str | None = None,
) -> dict:
    """Classify one ticket. Raises the named failure after the call is logged."""
    outcome = execute_call(
        client,
        budget,
        ticket_text=ticket_text,
        temperature=temperature,
        system_prompt=system_prompt,
        log_path=log_path,
        run_id=run_id,
        model=model,
    )
    if outcome.error is not None:
        raise outcome.error
    ticket = outcome.record["ticket"]
    if not isinstance(ticket, dict):
        raise ModelCallFailed(
            "the call was marked valid but no ticket JSON was saved",
            model=str(outcome.record.get("model") or DEFAULT_MODEL),
        )
    return ticket


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Classify one synthetic support ticket and log tokens, latency, and cost."
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--no-system-prompt", action="store_true")
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET_USD)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument(
        "--model",
        default=None,
        help=f"Model id. Overrides {MODEL_ENV}. Default: {DEFAULT_MODEL}.",
    )
    args = parser.parse_args(argv)
    if args.budget < 0:
        print("budget must be zero or positive.")
        return 1
    try:
        key = require_key()
        client = OpenAI(
            api_key=key,
            base_url=XAI_BASE_URL,
            max_retries=0,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        ticket = classify_ticket(
            client,
            Budget(cap_usd=args.budget),
            temperature=args.temperature,
            system_prompt=not args.no_system_prompt,
            log_path=args.log,
            model=args.model,
        )
    except TicketError as failure:
        print(failure)
        return 1
    print(json.dumps(ticket, indent=2))
    print(f"Logged to {args.log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

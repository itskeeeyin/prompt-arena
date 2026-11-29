"""Score five prompting patterns on the same labeled synthetic tickets.

The patterns are baseline, role, few-shot, step-by-step, and constraints.
Each one asks for the Week 2 JSON schema. The chat call, the budget, the
JSON check, and the JSONL log line all come from ticket_json.py.

Temperature stays at 0. One call per ticket per pattern. The shipped set is
10 tickets, so a full run is 50 short calls and should cost a few cents.
The $0.50 cap still stops the run.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pattern_tickets
import ticket_json
from pattern_tickets import (
    CATEGORY_RULES,
    EXAMPLES,
    SCORED_TICKETS,
    SEVERITY_RULES,
    SUMMARY_WORD_LIMIT,
    DatasetInvalid,
    ExampleLeak,
    LabeledTicket,
    check_dataset,
    example_answer,
    find_leak,
)
from ticket_experiment import update_readme
from ticket_json import (
    DEFAULT_BUDGET_USD,
    JSON_INSTRUCTIONS,
    MODEL,
    MODEL_ENV,
    TOKEN_PRICES_USD_PER_MILLION,
    Budget,
    InvalidJsonOutput,
    MissingApiKey,
    SchemaMismatch,
    TicketError,
    format_usd,
    log_call,
    measure_chat,
    new_run_id,
    require_key,
    resolve_model,
)

DEFAULT_TEMPERATURE = 0.0
DEFAULT_LOG_PATH = Path(__file__).resolve().parent / "runs" / "patterns.jsonl"
DEFAULT_README = Path(__file__).resolve().parent / "README.md"
README_START = "<!-- patterns-experiment-results:start -->"
README_END = "<!-- patterns-experiment-results:end -->"
CONTINUABLE = (InvalidJsonOutput, SchemaMismatch)

_TASK = "Classify the synthetic support ticket. There is no real customer. "


@dataclass(frozen=True)
class Pattern:
    pattern_id: str
    label: str


PATTERNS = (
    Pattern("baseline", "Baseline"),
    Pattern("role", "Role"),
    Pattern("few_shot", "Few-shot"),
    Pattern("step_by_step", "Step-by-step"),
    Pattern("constraints", "Constraints"),
)
PATTERN_IDS = tuple(pattern.pattern_id for pattern in PATTERNS)


@dataclass
class PatternSummary:
    pattern_id: str
    label: str
    calls: int
    valid: int
    severity_correct: int
    category_correct: int
    avg_input_tokens: float | None
    avg_output_tokens: float | None
    avg_latency_ms: float | None
    cost_usd: float


def system_prompt(pattern_id: str) -> str:
    """The system message for one pattern. Every pattern ends with the same schema."""
    if pattern_id == "baseline":
        body = _TASK
    elif pattern_id == "role":
        body = (
            "You are a senior escalation manager. "
            "You decide how serious a synthetic support ticket is, and which category it belongs in. "
            "There is no real customer. "
        )
    elif pattern_id == "few_shot":
        body = (
            _TASK
            + "Worked examples come first. They are other synthetic tickets, not the one to score. "
            "Match their JSON shape. Classify only the last ticket. "
        )
    elif pattern_id == "step_by_step":
        body = (
            _TASK
            + "Think through impact and urgency first. "
            "Do that in this order: "
            "impact (who is blocked, and is there a workaround), "
            "then urgency (does someone need to act now, or can it wait), "
            "then choose severity and category. "
            "Do not write those steps in the reply. "
        )
    elif pattern_id == "constraints":
        body = (
            _TASK
            + "Follow these rules. "
            + SEVERITY_RULES
            + " "
            + CATEGORY_RULES
            + f" The summary must be under {SUMMARY_WORD_LIMIT} words. "
        )
    else:
        raise ValueError(f"unknown pattern {pattern_id!r}")
    if not body.endswith(" "):
        body += " "
    return body + JSON_INSTRUCTIONS


def _scored_user_text(ticket: LabeledTicket) -> str:
    return "Classify this synthetic ticket.\n\n" + ticket.render()


def _example_user_text(example: LabeledTicket) -> str:
    return (
        "Worked example of a different synthetic ticket. This one is not scored.\n\n"
        + example.render()
    )


def build_messages(
    pattern_id: str,
    ticket: LabeledTicket,
    examples: tuple[LabeledTicket, ...] = EXAMPLES,
) -> list[dict[str, str]]:
    """Build the chat messages for one pattern and one scored ticket.

    The few-shot builder refuses when an example matches this ticket, so a
    prompt cannot be assembled that shows the model the answer.
    """
    if pattern_id not in PATTERN_IDS:
        raise ValueError(f"unknown pattern {pattern_id!r}")
    messages = [{"role": "system", "content": system_prompt(pattern_id)}]
    if pattern_id == "few_shot":
        leak = find_leak(tuple(examples), (ticket,))
        if leak is not None:
            example, scored, how = leak
            raise ExampleLeak(example.ticket_id, scored.ticket_id, how)
        for example in examples:
            messages.append({"role": "user", "content": _example_user_text(example)})
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(example_answer(example), ensure_ascii=False),
                }
            )
    messages.append({"role": "user", "content": _scored_user_text(ticket)})
    return messages


def score_ticket(parsed: dict | None, ticket: LabeledTicket) -> tuple[bool, bool]:
    """Severity and category count only when the reply is valid ticket JSON.

    A wrong type, or a reply that never parsed, is not correct.
    """
    if not isinstance(parsed, dict):
        return False, False
    return (
        parsed.get("severity") == ticket.expected_severity,
        parsed.get("category") == ticket.expected_category,
    )


def _record(
    *,
    pattern_id: str,
    ticket: LabeledTicket,
    measured,
    severity_correct: bool,
    category_correct: bool,
    temperature: float,
    run_id: str,
) -> dict:
    return {
        "category_correct": category_correct,
        "cost_usd": measured.cost_usd,
        "data": "synthetic",
        "error": measured.error_text,
        "expected_category": ticket.expected_category,
        "expected_severity": ticket.expected_severity,
        "input_tokens": measured.input_tokens,
        "latency_ms": measured.latency_ms,
        "logged_at": ticket_json._stamp(),
        "model": measured.model,
        "output_tokens": measured.output_tokens,
        "pattern": pattern_id,
        "price_usd_per_million": {
            "input": TOKEN_PRICES_USD_PER_MILLION["input"],
            "output": TOKEN_PRICES_USD_PER_MILLION["output"],
        },
        "raw": ticket_json._clip(ticket_json.redact(measured.raw)),
        "run_id": run_id,
        "severity_correct": severity_correct,
        "temperature": temperature,
        "ticket": measured.ticket,
        "ticket_id": ticket.ticket_id,
        "valid": measured.valid,
    }


def run_one(
    client,
    budget: Budget,
    pattern: Pattern,
    ticket: LabeledTicket,
    examples: tuple[LabeledTicket, ...],
    *,
    temperature: float,
    model: str,
    log_path: Path,
    run_id: str,
) -> tuple[dict, TicketError | None]:
    """Send one pattern on one ticket, score it, and append one JSONL line."""
    messages = build_messages(pattern.pattern_id, ticket, examples)
    measured = measure_chat(
        client,
        budget,
        messages,
        temperature=temperature,
        model=model,
    )
    parsed = measured.ticket if measured.valid else None
    severity_correct, category_correct = score_ticket(parsed, ticket)
    record = _record(
        pattern_id=pattern.pattern_id,
        ticket=ticket,
        measured=measured,
        severity_correct=severity_correct,
        category_correct=category_correct,
        temperature=temperature,
        run_id=run_id,
    )
    log_call(record, log_path)
    return record, measured.error


def run_patterns(
    client,
    budget: Budget,
    *,
    scored: tuple[LabeledTicket, ...] = SCORED_TICKETS,
    examples: tuple[LabeledTicket, ...] = EXAMPLES,
    log_path: Path = DEFAULT_LOG_PATH,
    run_id: str | None = None,
    model: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
) -> tuple[list[dict], TicketError | None]:
    """Run every pattern on every scored ticket.

    ExampleLeak and DatasetInvalid are raised before any request.
    A custom ticket list skips the 8-to-12 size check; the shipped lists do not.
    InvalidJsonOutput and SchemaMismatch stay in the log and the run continues.
    BudgetExceeded, ModelCallFailed, and ModelNotFound stop the run.
    Calls already made stay in the returned list and in the JSONL file.
    """
    shipped = scored is SCORED_TICKETS and examples is EXAMPLES
    check_dataset(scored, examples, enforce_size=shipped)
    run_id = run_id or new_run_id()
    chosen = resolve_model(model)
    records: list[dict] = []
    for pattern in PATTERNS:
        for ticket in scored:
            try:
                record, error = run_one(
                    client,
                    budget,
                    pattern,
                    ticket,
                    examples,
                    temperature=temperature,
                    model=chosen,
                    log_path=log_path,
                    run_id=run_id,
                )
            except TicketError as exc:
                return records, exc
            records.append(record)
            if error is not None and not isinstance(error, CONTINUABLE):
                return records, error
    return records, None


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _metric(records: list[dict], key: str) -> list[float]:
    values = []
    for record in records:
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        values.append(float(value))
    return values


def _hits(records: list[dict], key: str) -> int:
    return sum(1 for record in records if record.get(key) is True)


def _label_for(pattern_id: str) -> str:
    for pattern in PATTERNS:
        if pattern.pattern_id == pattern_id:
            return pattern.label
    return pattern_id


def summarize_pattern(pattern_id: str, records: list[dict]) -> PatternSummary:
    inputs = _metric(records, "input_tokens")
    outputs = _metric(records, "output_tokens")
    latencies = _metric(records, "latency_ms")
    costs = _metric(records, "cost_usd")
    return PatternSummary(
        pattern_id=pattern_id,
        label=_label_for(pattern_id),
        calls=len(records),
        valid=_hits(records, "valid"),
        severity_correct=_hits(records, "severity_correct"),
        category_correct=_hits(records, "category_correct"),
        avg_input_tokens=_mean(inputs),
        avg_output_tokens=_mean(outputs),
        avg_latency_ms=_mean(latencies),
        cost_usd=sum(costs),
    )


def _buckets(records: list[dict]) -> dict[str, list[dict]]:
    buckets = {pattern.pattern_id: [] for pattern in PATTERNS}
    extras: list[str] = []
    for record in records:
        pattern_id = str(record.get("pattern"))
        if pattern_id not in buckets:
            buckets[pattern_id] = []
            extras.append(pattern_id)
        buckets[pattern_id].append(record)
    return buckets


def summarize(records: list[dict]) -> list[PatternSummary]:
    """One row per pattern, including patterns that never ran (they show 0 calls)."""
    buckets = _buckets(records)
    order = [pattern.pattern_id for pattern in PATTERNS]
    order.extend(pattern_id for pattern_id in buckets if pattern_id not in order)
    return [summarize_pattern(pattern_id, buckets[pattern_id]) for pattern_id in order]


def _fmt_int(value: float | None) -> str:
    if value is None:
        return "n/a"
    return str(round(value))


def _fmt_hits(hits: int, calls: int) -> str:
    if calls == 0:
        return "0/0"
    percent = round(100 * hits / calls)
    return f"{hits}/{calls} ({percent}%)"


def render_table(rows: list[PatternSummary]) -> str:
    header = (
        "| Pattern | Calls | Valid JSON | Severity | Category | "
        "Avg input tokens | Avg output tokens | Avg latency (ms) | Cost (USD) |"
    )
    separator = "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    lines = [header, separator]
    for row in rows:
        lines.append(
            f"| {row.label} | {row.calls} | {_fmt_hits(row.valid, row.calls)} | "
            f"{_fmt_hits(row.severity_correct, row.calls)} | "
            f"{_fmt_hits(row.category_correct, row.calls)} | "
            f"{_fmt_int(row.avg_input_tokens)} | {_fmt_int(row.avg_output_tokens)} | "
            f"{_fmt_int(row.avg_latency_ms)} | {format_usd(row.cost_usd)} |"
        )
    return "\n".join(lines)


def _pattern_sentence(label: str, records: list[dict]) -> str:
    calls = len(records)
    if calls == 0:
        return f"{label}: no calls."
    return (
        f"{label}: JSON {_hits(records, 'valid')} of {calls}, "
        f"severity {_hits(records, 'severity_correct')} of {calls}, "
        f"category {_hits(records, 'category_correct')} of {calls}."
    )


def _call_count(count: int) -> str:
    word = "call" if count == 1 else "calls"
    return f"{count} {word}"


def _compare_sentence(label: str, records: list[dict], baseline: list[dict]) -> str | None:
    if not records:
        return None
    if len(records) != len(baseline):
        return (
            f"{label} ran {_call_count(len(records))} and baseline ran {_call_count(len(baseline))}, "
            "so those counts are not compared."
        )
    return (
        f"{label} against baseline: "
        f"severity {_hits(baseline, 'severity_correct')} to {_hits(records, 'severity_correct')}, "
        f"category {_hits(baseline, 'category_correct')} to {_hits(records, 'category_correct')}."
    )


def _input_token_sentence(buckets: dict[str, list[dict]]) -> str | None:
    parts = []
    for pattern in PATTERNS:
        average = _mean(_metric(buckets[pattern.pattern_id], "input_tokens"))
        if average is None:
            continue
        parts.append(f"{pattern.label} {round(average)}")
    if len(parts) < 2:
        return None
    return "Average input tokens per call: " + ", ".join(parts) + "."


def plain_language_note(
    records: list[dict],
    *,
    cap_usd: float,
    stopped: TicketError | None,
) -> str:
    """Say what the five prompts did, using only the calls that actually ran."""
    buckets = _buckets(records)
    sentences = [_pattern_sentence(pattern.label, buckets[pattern.pattern_id]) for pattern in PATTERNS]
    baseline = buckets["baseline"]
    for pattern in PATTERNS:
        if pattern.pattern_id == "baseline":
            continue
        sentence = _compare_sentence(pattern.label, buckets[pattern.pattern_id], baseline)
        if sentence is not None:
            sentences.append(sentence)
    token_sentence = _input_token_sentence(buckets)
    if token_sentence is not None:
        sentences.append(token_sentence)
    costs = _metric(records, "cost_usd")
    sentences.append(
        f"Estimated cost for these calls is {format_usd(sum(costs))}. "
        f"The cap for the run is {format_usd(cap_usd)}."
    )
    if stopped is not None:
        sentences.append(f"The run stopped early. {stopped}")
    return " ".join(sentences)


def _total_line(records: list[dict]) -> str:
    calls = len(records)
    return (
        f"Total: {calls} calls, "
        f"valid JSON {_fmt_hits(_hits(records, 'valid'), calls)}, "
        f"severity {_fmt_hits(_hits(records, 'severity_correct'), calls)}, "
        f"category {_fmt_hits(_hits(records, 'category_correct'), calls)}, "
        f"estimated cost {format_usd(sum(_metric(records, 'cost_usd')))}."
    )


def _report_model(records: list[dict]) -> str:
    names = sorted({str(record["model"]) for record in records if record.get("model")})
    if len(names) == 1:
        return names[0]
    if not names:
        return MODEL
    return ", ".join(names)


def render_report(
    records: list[dict],
    *,
    cap_usd: float,
    stopped: TicketError | None = None,
) -> str:
    if not records:
        lines = ["No calls were logged."]
        if stopped is not None:
            lines.extend(["", str(stopped)])
        return "\n".join(lines)

    run_ids = sorted({str(record.get("run_id")) for record in records})
    model_name = _report_model(records)
    if len(run_ids) == 1:
        heading = f"Run `{run_ids[0]}` on `{model_name}`."
    else:
        listed = ", ".join(f"`{run_id}`" for run_id in run_ids)
        heading = f"Runs {listed} on `{model_name}`."
    return "\n".join(
        [
            heading,
            "",
            render_table(summarize(records)),
            "",
            _total_line(records),
            "",
            "Valid JSON means the reply parsed and matched the schema "
            "(severity, category, summary, next_step). "
            "Severity and category count as correct only when that JSON is valid "
            "and the value matches the hand-written label on the ticket. "
            "Cost uses `TOKEN_PRICES_USD_PER_MILLION` in `ticket_json.py`.",
            "",
            "### What changed",
            "",
            plain_language_note(records, cap_usd=cap_usd, stopped=stopped),
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare five prompting patterns on labeled synthetic support tickets."
    )
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET_USD)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--readme", type=Path, default=DEFAULT_README)
    parser.add_argument(
        "--no-readme",
        action="store_true",
        help="Print the table only. Leave README.md unchanged.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Model id. Overrides {MODEL_ENV}. Default: {MODEL}.",
    )
    args = parser.parse_args(argv)
    if args.budget < 0:
        print("budget must be zero or positive.")
        return 1
    try:
        check_dataset(pattern_tickets.SCORED_TICKETS, pattern_tickets.EXAMPLES)
    except (ExampleLeak, DatasetInvalid) as failure:
        print(failure)
        return 1
    try:
        key = require_key()
    except MissingApiKey as failure:
        print(failure)
        return 1

    client = ticket_json.OpenAI(
        api_key=key,
        base_url=ticket_json.XAI_BASE_URL,
        max_retries=0,
        timeout=ticket_json.REQUEST_TIMEOUT_SECONDS,
    )
    records, stopped = run_patterns(
        client,
        Budget(cap_usd=args.budget),
        scored=pattern_tickets.SCORED_TICKETS,
        examples=pattern_tickets.EXAMPLES,
        log_path=args.log,
        model=args.model,
        temperature=args.temperature,
    )
    report = render_report(records, cap_usd=args.budget, stopped=stopped)
    print(report)
    print(f"\nLogged to {args.log}")
    if not args.no_readme:
        update_readme(args.readme, report, start=README_START, end=README_END)
        print(f"Wrote the comparison into {args.readme}")
    if stopped is not None:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

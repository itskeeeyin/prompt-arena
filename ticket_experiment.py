"""Run one synthetic ticket on a 2x2 grid and write a comparison.

Temperature 0.0 and 1.0, each with a system prompt and with the instructions
only in the user message. Each cell repeats. The table lands in the README
between the ticket-experiment-results markers.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import ticket_json
from ticket_json import (
    DEFAULT_BUDGET_USD,
    MODEL,
    SYNTHETIC_TICKET,
    Budget,
    InvalidJsonOutput,
    MissingApiKey,
    SchemaMismatch,
    MODEL_ENV,
    TicketError,
    answer_identity,
    execute_call,
    format_usd,
    new_run_id,
    require_key,
)

TEMPERATURES = (0.0, 1.0)
SYSTEM_PROMPT_SETTINGS = (False, True)
DEFAULT_REPEATS = 3
README_START = "<!-- ticket-experiment-results:start -->"
README_END = "<!-- ticket-experiment-results:end -->"
DEFAULT_LOG_PATH = Path(__file__).resolve().parent / "runs" / "experiment.jsonl"
DEFAULT_README = Path(__file__).resolve().parent / "README.md"

CONTINUABLE = (InvalidJsonOutput, SchemaMismatch)


@dataclass
class ConditionSummary:
    temperature: float
    system_prompt: bool
    calls: int
    valid: int
    distinct: int | None
    avg_input_tokens: float | None
    avg_output_tokens: float | None
    avg_latency_ms: float | None
    cost_usd: float


def iter_grid(repeats: int):
    """Yield (temperature, system_prompt) for every call in the grid."""
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1 (got {repeats})")
    for temperature in TEMPERATURES:
        for system_prompt in SYSTEM_PROMPT_SETTINGS:
            for _ in range(repeats):
                yield temperature, system_prompt


def run_experiment(
    client,
    budget: Budget,
    *,
    repeats: int = DEFAULT_REPEATS,
    log_path: Path = DEFAULT_LOG_PATH,
    run_id: str | None = None,
    ticket_text: str = SYNTHETIC_TICKET,
    model: str | None = None,
) -> tuple[list[dict], TicketError | None]:
    """Run the grid. Validation failures stay in the log and the grid continues.

    BudgetExceeded, ModelCallFailed, and ModelNotFound stop the run. Calls
    already made stay in the returned list and in the JSONL file.
    """
    run_id = run_id or new_run_id()
    records: list[dict] = []
    for temperature, system_prompt in iter_grid(repeats):
        try:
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
        except TicketError as exc:
            return records, exc
        records.append(outcome.record)
        if outcome.error is not None and not isinstance(outcome.error, CONTINUABLE):
            return records, outcome.error
    return records, None


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def variation_counts(records: list[dict]) -> tuple[int, int] | None:
    """Return (distinct valid replies, valid replies), or None when nothing was valid."""
    valid = [
        record
        for record in records
        if record.get("valid") and isinstance(record.get("ticket"), dict)
    ]
    if not valid:
        return None
    distinct = len({answer_identity(record["ticket"]) for record in valid})
    return distinct, len(valid)


def _metric(records: list[dict], key: str) -> list[float]:
    values = []
    for record in records:
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        values.append(float(value))
    return values


def summarize_condition(
    temperature: float,
    system_prompt: bool,
    records: list[dict],
) -> ConditionSummary:
    found = variation_counts(records)
    inputs = _metric(records, "input_tokens")
    outputs = _metric(records, "output_tokens")
    latencies = _metric(records, "latency_ms")
    costs = _metric(records, "cost_usd")
    return ConditionSummary(
        temperature=temperature,
        system_prompt=system_prompt,
        calls=len(records),
        valid=0 if found is None else found[1],
        distinct=None if found is None else found[0],
        avg_input_tokens=_mean(inputs),
        avg_output_tokens=_mean(outputs),
        avg_latency_ms=_mean(latencies),
        cost_usd=sum(costs),
    )


def summarize(records: list[dict]) -> list[ConditionSummary]:
    """One row per grid cell, including cells that never ran (they show 0 calls)."""
    buckets: dict[tuple[float, bool], list[dict]] = {
        (temperature, system_prompt): []
        for temperature in TEMPERATURES
        for system_prompt in SYSTEM_PROMPT_SETTINGS
    }
    extras: list[tuple[float, bool]] = []
    for record in records:
        key = (float(record["temperature"]), bool(record["system_prompt"]))
        if key not in buckets:
            buckets[key] = []
            extras.append(key)
        buckets[key].append(record)
    order = [
        (temperature, system_prompt)
        for temperature in TEMPERATURES
        for system_prompt in SYSTEM_PROMPT_SETTINGS
    ]
    order.extend(extras)
    return [
        summarize_condition(temperature, system_prompt, buckets[(temperature, system_prompt)])
        for temperature, system_prompt in order
    ]


def _fmt_int(value: float | None) -> str:
    if value is None:
        return "n/a"
    return str(round(value))


def _fmt_validity(valid: int, calls: int) -> str:
    if calls == 0:
        return "0/0"
    percent = round(100 * valid / calls)
    return f"{valid}/{calls} ({percent}%)"


def _fmt_variation(distinct: int | None, valid: int) -> str:
    """Distinct answers out of valid replies. 1 of 4 means the replies agreed."""
    if distinct is None or valid == 0:
        return "n/a"
    return f"{distinct} of {valid}"


def render_table(rows: list[ConditionSummary]) -> str:
    header = (
        "| Temperature | System prompt | Calls | Valid JSON | Variation | "
        "Avg input tokens | Avg output tokens | Avg latency (ms) | Cost (USD) |"
    )
    separator = "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    lines = [header, separator]
    for row in rows:
        prompt = "yes" if row.system_prompt else "no"
        lines.append(
            f"| {row.temperature:.1f} | {prompt} | {row.calls} | "
            f"{_fmt_validity(row.valid, row.calls)} | {_fmt_variation(row.distinct, row.valid)} | "
            f"{_fmt_int(row.avg_input_tokens)} | {_fmt_int(row.avg_output_tokens)} | "
            f"{_fmt_int(row.avg_latency_ms)} | {format_usd(row.cost_usd)} |"
        )
    return "\n".join(lines)


def _rate_sentence(label: str, records: list[dict]) -> str:
    calls = len(records)
    valid = sum(1 for record in records if record.get("valid"))
    if calls == 0:
        return f"{label}: no calls."
    percent = round(100 * valid / calls)
    return f"{label}: {valid} of {calls} replies were valid JSON ({percent}%)."


def _variation_sentence(label: str, records: list[dict]) -> str:
    found = variation_counts(records)
    if found is None:
        return f"{label}: no valid replies, so variation is n/a."
    distinct, valid = found
    if distinct == 1:
        how = "the valid replies agreed"
    elif distinct == valid:
        how = "every valid reply was different"
    else:
        how = "some valid replies differed"
    return f"{label}: {distinct} distinct answer{'s' if distinct != 1 else ''} out of {valid} valid replies, so {how}."


def plain_language_note(
    records: list[dict],
    *,
    cap_usd: float,
    stopped: TicketError | None,
) -> str:
    """Say what the grid showed, using only the calls that actually ran."""
    sentences: list[str] = []
    for system_prompt, label in ((True, "System prompt on"), (False, "System prompt off")):
        group = [record for record in records if bool(record.get("system_prompt")) is system_prompt]
        if group:
            sentences.append(_rate_sentence(label, group))
    for temperature in TEMPERATURES:
        group = [record for record in records if float(record.get("temperature")) == temperature]
        if group:
            sentences.append(_variation_sentence(f"Temperature {temperature:.1f}", group))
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
    valid = sum(1 for record in records if record.get("valid"))
    costs = _metric(records, "cost_usd")
    return (
        f"Total: {calls} calls, {_fmt_validity(valid, calls)} valid JSON, "
        f"estimated cost {format_usd(sum(costs))}."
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
            "Variation is distinct answers out of valid replies: "
            "1 of 4 means the replies agreed, and 4 of 4 means every reply was different. "
            "Cost uses `TOKEN_PRICES_USD_PER_MILLION` in `ticket_json.py`.",
            "",
            "### What changed",
            "",
            plain_language_note(records, cap_usd=cap_usd, stopped=stopped),
        ]
    )


def update_readme(
    path: Path,
    body: str,
    *,
    start: str = README_START,
    end: str = README_END,
) -> None:
    """Replace the marked results block. The rest of the file stays as it is."""
    text = path.read_text(encoding="utf-8")
    start_at = text.find(start)
    end_at = text.find(end)
    if start_at == -1 or end_at == -1 or end_at < start_at:
        raise RuntimeError(
            f"{path} is missing the markers {start} and {end}, "
            "so the results table has nowhere to go."
        )
    updated = text[: start_at + len(start)] + "\n\n" + body.strip() + "\n\n" + text[end_at:]
    if not updated.endswith("\n"):
        updated += "\n"
    path.write_text(updated, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare temperature and a system prompt on one synthetic support ticket."
    )
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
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
    if args.repeats < 1:
        print("repeats must be at least 1.")
        return 1
    if args.budget < 0:
        print("budget must be zero or positive.")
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
    records, stopped = run_experiment(
        client,
        Budget(cap_usd=args.budget),
        repeats=args.repeats,
        log_path=args.log,
        model=args.model,
    )
    report = render_report(records, cap_usd=args.budget, stopped=stopped)
    print(report)
    print(f"\nLogged to {args.log}")
    if not args.no_readme:
        update_readme(args.readme, report)
        print(f"Wrote the comparison into {args.readme}")
    if stopped is not None:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

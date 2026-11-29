"""Offline tests for the prompting-patterns experiment. No network and no API key."""

import json
import stat
from pathlib import Path

import pytest

from pattern_tickets import (
    EXAMPLES,
    EXAMPLE_MAX,
    EXAMPLE_MIN,
    SCORED_MAX,
    SCORED_MIN,
    SCORED_TICKETS,
    SUMMARY_WORD_LIMIT,
    DatasetInvalid,
    ExampleLeak,
    LabeledTicket,
    check_dataset,
    example_answer,
    find_leak,
)
from patterns_experiment import (
    DEFAULT_TEMPERATURE,
    PATTERNS,
    README_END,
    README_START,
    build_messages,
    main,
    plain_language_note,
    render_report,
    run_patterns,
    score_ticket,
    system_prompt,
)
from test_ticket_json import FakeClient
from ticket_experiment import README_END as WEEK2_END
from ticket_experiment import README_START as WEEK2_START
from ticket_json import (
    DEFAULT_BUDGET_USD,
    DEFAULT_MODEL,
    JSON_INSTRUCTIONS,
    MODEL_ENV,
    Budget,
    BudgetExceeded,
    ModelCallFailed,
    ModelNotFound,
    TicketError,
    estimate_cost_usd,
)

ROOT = Path(__file__).resolve().parent
LOW_OTHER = json.dumps(
    {
        "severity": "low",
        "category": "other",
        "summary": "Practice summary for this synthetic ticket.",
        "next_step": "Practice next step for this synthetic ticket.",
    }
)
BANNED = ("recruiter", "resume", "job hunt", "hiring")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _blob(messages) -> str:
    return json.dumps(messages)


def _copy(**changes) -> LabeledTicket:
    base = SCORED_TICKETS[0]
    fields = {
        "ticket_id": base.ticket_id,
        "subject": base.subject,
        "details": base.details,
        "expected_severity": base.expected_severity,
        "expected_category": base.expected_category,
        "summary": "",
        "next_step": "",
    }
    fields.update(changes)
    return LabeledTicket(**fields)


def test_shipped_tickets_are_synthetic_labeled_and_held_out_from_the_examples():
    assert SCORED_MIN <= len(SCORED_TICKETS) <= SCORED_MAX
    assert EXAMPLE_MIN <= len(EXAMPLES) <= EXAMPLE_MAX
    assert len(SCORED_TICKETS) == 10
    assert len(EXAMPLES) == 3
    check_dataset()
    scored_ids = {ticket.ticket_id for ticket in SCORED_TICKETS}
    example_ids = {ticket.ticket_id for ticket in EXAMPLES}
    assert scored_ids.isdisjoint(example_ids)
    for ticket in SCORED_TICKETS:
        assert ticket.ticket_id.startswith("syn-")
        assert "not a real customer" in ticket.render()
        assert "Synthetic support ticket" in ticket.render()
        assert ticket.expected_severity
        assert ticket.expected_category
    for example in EXAMPLES:
        assert example.ticket_id.startswith("ex-")
        answer = example_answer(example)
        assert answer["severity"] == example.expected_severity
        assert answer["category"] == example.expected_category
        assert len(answer["summary"].split()) < SUMMARY_WORD_LIMIT
    assert find_leak(EXAMPLES, SCORED_TICKETS) is None


def test_patterns_cover_baseline_role_few_shot_steps_and_constraints():
    assert [pattern.pattern_id for pattern in PATTERNS] == [
        "baseline",
        "role",
        "few_shot",
        "step_by_step",
        "constraints",
    ]
    assert DEFAULT_TEMPERATURE == 0.0
    assert DEFAULT_BUDGET_USD == 0.50


def test_score_ticket_counts_a_match_only_when_the_json_is_present():
    ticket = SCORED_TICKETS[0]
    assert ticket.expected_severity == "critical"
    assert ticket.expected_category == "bug"
    correct = {
        "severity": "critical",
        "category": "bug",
        "summary": "Checkout is down.",
        "next_step": "Page the on-call.",
    }
    assert score_ticket(correct, ticket) == (True, True)
    wrong_severity = {**correct, "severity": "low"}
    assert score_ticket(wrong_severity, ticket) == (False, True)
    wrong_category = {**correct, "category": "billing"}
    assert score_ticket(wrong_category, ticket) == (True, False)
    assert score_ticket(None, ticket) == (False, False)
    assert score_ticket("critical", ticket) == (False, False)


def test_prompts_share_the_schema_and_each_pattern_adds_one_thing():
    ticket = SCORED_TICKETS[0]
    prompts = {pattern.pattern_id: system_prompt(pattern.pattern_id) for pattern in PATTERNS}
    for pattern_id, prompt in prompts.items():
        assert JSON_INSTRUCTIONS in prompt
        assert "synthetic" in prompt.lower()
        for banned in BANNED:
            assert banned not in prompt.lower()
        messages = build_messages(pattern_id, ticket, EXAMPLES)
        assert messages[-1]["role"] == "user"
        assert ticket.subject in messages[-1]["content"]
        assert "not a real customer" in messages[-1]["content"]
        assert ticket.expected_severity not in messages[-1]["content"]

    assert "senior escalation manager" not in prompts["baseline"]
    assert "Think through impact and urgency first" not in prompts["baseline"]
    assert "Severity rules:" not in prompts["baseline"]
    assert f"under {SUMMARY_WORD_LIMIT} words" not in prompts["baseline"]
    assert "Worked examples come first" not in prompts["baseline"]

    assert prompts["role"].startswith("You are a senior escalation manager.")
    assert "Think through impact" not in prompts["role"]
    assert "Severity rules:" not in prompts["role"]

    assert "Think through impact and urgency first" in prompts["step_by_step"]
    assert "Do not write those steps in the reply." in prompts["step_by_step"]
    assert "senior escalation manager" not in prompts["step_by_step"]
    assert "Severity rules:" not in prompts["step_by_step"]

    assert "Severity rules:" in prompts["constraints"]
    assert "Category rules:" in prompts["constraints"]
    assert f"under {SUMMARY_WORD_LIMIT} words" in prompts["constraints"]
    assert "senior escalation manager" not in prompts["constraints"]
    assert "Think through impact" not in prompts["constraints"]


def test_few_shot_prompt_uses_only_the_held_out_examples():
    ticket = SCORED_TICKETS[3]
    messages = build_messages("few_shot", ticket, EXAMPLES)
    roles = [message["role"] for message in messages]
    assert roles == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    blob = _blob(messages)
    for example in EXAMPLES:
        assert example.subject in blob
        assert example.summary in blob
        assert example.ticket_id not in blob
    for other in SCORED_TICKETS:
        if other is ticket:
            continue
        assert other.subject not in blob
    assert ticket.subject in messages[-1]["content"]
    assert "not scored" in messages[1]["content"]
    for banned in BANNED:
        assert banned not in blob.lower()


@pytest.mark.parametrize(
    "changes, how",
    [
        ({"ticket_id": EXAMPLES[0].ticket_id, "subject": "A different subject about widgets"}, "same id"),
        ({"ticket_id": "syn-copy", "subject": EXAMPLES[0].subject}, "same subject"),
        ({"ticket_id": "syn-copy", "details": EXAMPLES[1].details}, "same details"),
    ],
)
def test_example_leak_names_the_match_and_sends_no_call(tmp_path, changes, how):
    leaked = _copy(**changes)
    client = FakeClient([(LOW_OTHER, 10, 4)])
    log_path = tmp_path / "patterns.jsonl"
    with pytest.raises(ExampleLeak) as info:
        run_patterns(
            client,
            Budget(cap_usd=0.50),
            scored=(leaked,),
            examples=EXAMPLES,
            log_path=log_path,
        )
    message = str(info.value)
    assert message.startswith("ExampleLeak:")
    assert leaked.ticket_id in message
    assert how in message
    assert "No call was sent." in message
    assert isinstance(info.value, TicketError)
    assert client.calls == []
    assert not log_path.exists()


def test_example_leak_when_a_scored_subject_is_pasted_into_an_example():
    pasted = LabeledTicket(
        "ex-paste",
        "A totally different example subject here",
        "Notes say Checkout fails for every customer, which is the scored case.",
        "low",
        "how_to",
        summary="The notes repeat a scored subject.",
        next_step="Do not use this example.",
    )
    found = find_leak((pasted,), (SCORED_TICKETS[0],))
    assert found is not None
    example, ticket, how = found
    assert example.ticket_id == "ex-paste"
    assert ticket.ticket_id == "syn-checkout-down"
    assert how == "the scored subject appears in the example"
    with pytest.raises(ExampleLeak):
        check_dataset((SCORED_TICKETS[0],), (pasted,), enforce_size=False)


def test_dataset_invalid_rejects_a_bad_label_a_written_answer_and_the_wrong_size():
    bad_label = _copy(ticket_id="syn-urgent", expected_severity="urgent")
    with pytest.raises(DatasetInvalid) as info:
        check_dataset((bad_label,), EXAMPLES[:2], enforce_size=False)
    assert "syn-urgent" in str(info.value)
    assert "No call was sent." in str(info.value)

    answered = _copy(ticket_id="syn-answered", summary="This is the answer.")
    with pytest.raises(DatasetInvalid) as info:
        check_dataset((answered,), EXAMPLES[:2], enforce_size=False)
    assert "written answer" in str(info.value)

    with pytest.raises(DatasetInvalid) as info:
        check_dataset(SCORED_TICKETS[:7], EXAMPLES, enforce_size=True)
    assert "8 to 12" in str(info.value)


def test_build_messages_raises_example_leak_before_a_few_shot_prompt_exists():
    leaked = _copy(ticket_id="syn-copy", subject=EXAMPLES[2].subject)
    with pytest.raises(ExampleLeak) as info:
        build_messages("few_shot", leaked, EXAMPLES)
    assert EXAMPLES[2].ticket_id in str(info.value)
    assert "syn-copy" in str(info.value)
    baseline = build_messages("baseline", leaked, EXAMPLES)
    assert leaked.subject in baseline[-1]["content"]
    assert EXAMPLES[2].summary not in _blob(baseline)


def test_constant_reply_is_scored_against_the_hand_written_labels(tmp_path):
    calls = len(SCORED_TICKETS) * len(PATTERNS)
    client = FakeClient([(LOW_OTHER, 100, 40)] * calls)
    log_path = tmp_path / "patterns.jsonl"
    records, stopped = run_patterns(
        client,
        Budget(cap_usd=0.50),
        log_path=log_path,
        run_id="score",
        temperature=0.0,
    )
    assert stopped is None
    assert len(records) == calls
    assert len(_read_jsonl(log_path)) == calls
    assert len(client.calls) == calls
    low_ids = {ticket.ticket_id for ticket in SCORED_TICKETS if ticket.expected_severity == "low"}
    other_ids = {ticket.ticket_id for ticket in SCORED_TICKETS if ticket.expected_category == "other"}
    assert low_ids == {"syn-receipt-copy", "syn-invite-steps", "syn-icon-pixels", "syn-kanban-wish"}
    assert other_ids == {"syn-kanban-wish"}

    for record in records:
        assert record["valid"] is True
        assert record["data"] == "synthetic"
        assert record["temperature"] == 0.0
        assert record["model"] == DEFAULT_MODEL
        assert record["run_id"] == "score"
        assert record["input_tokens"] == 100
        assert record["output_tokens"] == 40
        assert record["cost_usd"] == pytest.approx(estimate_cost_usd(100, 40))
        assert record["latency_ms"] >= 0
        assert record["error"] is None
        expected_severity = record["ticket_id"] in low_ids
        expected_category = record["ticket_id"] in other_ids
        assert record["severity_correct"] is expected_severity
        assert record["category_correct"] is expected_category

    by_pattern = {}
    for record in records:
        by_pattern.setdefault(record["pattern"], []).append(record)
    assert set(by_pattern) == {pattern.pattern_id for pattern in PATTERNS}
    for group in by_pattern.values():
        assert len(group) == 10
        assert sum(record["severity_correct"] for record in group) == 4
        assert sum(record["category_correct"] for record in group) == 1

    assert [message["role"] for message in client.calls[0]["messages"]] == ["system", "user"]
    assert "senior escalation manager" not in _blob(client.calls[0]["messages"])
    role_call = client.calls[len(SCORED_TICKETS)]
    assert "You are a senior escalation manager." in role_call["messages"][0]["content"]
    few_shot_call = client.calls[len(SCORED_TICKETS) * 2]
    assert [message["role"] for message in few_shot_call["messages"]][-2:] == ["assistant", "user"]
    assert EXAMPLES[0].subject in _blob(few_shot_call["messages"])
    step_call = client.calls[len(SCORED_TICKETS) * 3]
    assert "Think through impact and urgency first" in step_call["messages"][0]["content"]
    rules_call = client.calls[len(SCORED_TICKETS) * 4]
    assert f"under {SUMMARY_WORD_LIMIT} words" in rules_call["messages"][0]["content"]
    assert all(call["temperature"] == 0.0 for call in client.calls)
    assert all(call["model"] == DEFAULT_MODEL for call in client.calls)

    report = render_report(records, cap_usd=0.50)
    assert "| Baseline | 10 | 10/10 (100%) | 4/10 (40%) | 1/10 (10%) | 100 | 40 |" in report
    assert "| Few-shot | 10 | 10/10 (100%) | 4/10 (40%) | 1/10 (10%) |" in report
    assert "### What changed" in report
    assert "severity 4 of 10" in report
    assert "category 1 of 10" in report


def test_invalid_json_and_schema_mismatch_do_not_stop_the_run(tmp_path):
    bad_schema = json.dumps(
        {
            "severity": "urgent",
            "category": "bug",
            "summary": "Checkout is down.",
            "next_step": "Look.",
        }
    )
    subset = SCORED_TICKETS[:2]
    replies = [("nope", 11, 3), (bad_schema, 12, 4)] + [(LOW_OTHER, 13, 5)] * 8
    client = FakeClient(replies)
    records, stopped = run_patterns(
        client,
        Budget(cap_usd=0.50),
        scored=subset,
        log_path=tmp_path / "patterns.jsonl",
        run_id="keep",
    )
    assert stopped is None
    assert len(client.calls) == 10
    assert records[0]["valid"] is False
    assert records[0]["severity_correct"] is False
    assert records[0]["category_correct"] is False
    assert "InvalidJsonOutput" in records[0]["error"]
    assert records[0]["input_tokens"] == 11
    assert "SchemaMismatch" in records[1]["error"]
    assert records[1]["cost_usd"] == pytest.approx(estimate_cost_usd(12, 4))
    assert records[2]["valid"] is True


def test_budget_cap_stops_after_the_call_that_crosses_it(tmp_path):
    client = FakeClient([(LOW_OTHER, 800_000, 0)] * 5)
    records, stopped = run_patterns(
        client,
        Budget(cap_usd=0.50),
        log_path=tmp_path / "patterns.jsonl",
        run_id="over",
    )
    assert isinstance(stopped, BudgetExceeded)
    assert "$1.00" in str(stopped)
    assert "$0.50" in str(stopped)
    assert len(client.calls) == 1
    assert len(records) == 1
    assert records[0]["pattern"] == "baseline"
    assert records[0]["ticket_id"] == SCORED_TICKETS[0].ticket_id
    assert records[0]["cost_usd"] == pytest.approx(1.0)
    assert "BudgetExceeded" in records[0]["error"]
    report = render_report(records, cap_usd=0.50, stopped=stopped)
    assert "| Baseline | 1 |" in report
    assert "| Role | 0 | 0/0 | 0/0 | 0/0 |" in report
    assert "| Few-shot | 0 | 0/0 | 0/0 | 0/0 |" in report
    assert "The run stopped early." in report
    assert "BudgetExceeded:" in report


def test_exact_cap_blocks_the_next_call_before_it_is_sent(tmp_path):
    client = FakeClient([(LOW_OTHER, 400_000, 0), (LOW_OTHER, 1, 1)])
    records, stopped = run_patterns(
        client,
        Budget(cap_usd=0.50),
        log_path=tmp_path / "patterns.jsonl",
    )
    assert len(client.calls) == 1
    assert len(records) == 1
    assert records[0]["error"] is None
    assert isinstance(stopped, BudgetExceeded)
    assert "already" in str(stopped)


def test_zero_cap_sends_nothing(tmp_path):
    client = FakeClient([(LOW_OTHER, 10, 4)])
    log_path = tmp_path / "patterns.jsonl"
    records, stopped = run_patterns(client, Budget(cap_usd=0), log_path=log_path)
    assert records == []
    assert client.calls == []
    assert isinstance(stopped, BudgetExceeded)
    assert not log_path.exists()
    report = render_report(records, cap_usd=0, stopped=stopped)
    assert "No calls were logged." in report
    assert "BudgetExceeded" in report


def test_model_not_found_stops_before_the_second_call(tmp_path):
    class NotFound(Exception):
        status_code = 404

    client = FakeClient([NotFound("Error code: 404"), (LOW_OTHER, 10, 4)])
    records, stopped = run_patterns(
        client,
        Budget(cap_usd=0.50),
        log_path=tmp_path / "patterns.jsonl",
        model="grok-build-0.1",
    )
    assert isinstance(stopped, ModelNotFound)
    assert "grok-build-0.1" in str(stopped)
    assert "--model" in str(stopped)
    assert MODEL_ENV in str(stopped)
    assert len(client.calls) == 1
    assert client.calls[0]["model"] == "grok-build-0.1"
    assert records[0]["model"] == "grok-build-0.1"
    assert records[0]["valid"] is False


def test_model_call_failure_stops_and_redacts_the_key(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "sk-test-secret-value")
    client = FakeClient([RuntimeError("rejected sk-test-secret-value")])
    log_path = tmp_path / "patterns.jsonl"
    records, stopped = run_patterns(client, Budget(cap_usd=0.50), log_path=log_path)
    assert isinstance(stopped, ModelCallFailed)
    assert "sk-test-secret-value" not in str(stopped)
    assert "[redacted]" in str(stopped)
    assert len(client.calls) == 1
    assert "sk-test-secret-value" not in log_path.read_text(encoding="utf-8")
    assert records[0]["input_tokens"] is None
    assert records[0]["cost_usd"] is None


def test_plain_language_note_compares_patterns_with_baseline():
    def row(pattern, severity_correct, category_correct, valid=True, tokens=100):
        return {
            "pattern": pattern,
            "valid": valid,
            "severity_correct": severity_correct and valid,
            "category_correct": category_correct and valid,
            "input_tokens": tokens,
            "output_tokens": 40,
            "latency_ms": 200,
            "cost_usd": estimate_cost_usd(tokens, 40),
            "run_id": "demo",
            "model": DEFAULT_MODEL,
        }

    records = [
        row("baseline", True, True),
        row("baseline", False, True),
        row("role", True, False),
        row("role", True, False),
        row("few_shot", True, True, tokens=300),
        row("constraints", False, False, valid=False),
        row("constraints", False, False, valid=False),
    ]
    note = plain_language_note(records, cap_usd=0.50, stopped=None)
    assert "Baseline: JSON 2 of 2, severity 1 of 2, category 2 of 2." in note
    assert "Role: JSON 2 of 2, severity 2 of 2, category 0 of 2." in note
    assert "Few-shot: JSON 1 of 1, severity 1 of 1, category 1 of 1." in note
    assert "Step-by-step: no calls." in note
    assert "Constraints: JSON 0 of 2, severity 0 of 2, category 0 of 2." in note
    assert "Role against baseline: severity 1 to 2, category 2 to 0." in note
    assert "Few-shot ran 1 call and baseline ran 2 calls, so those counts are not compared." in note
    assert "Constraints against baseline: severity 1 to 0, category 2 to 0." in note
    assert "Average input tokens per call: Baseline 100, Role 100, Few-shot 300, Constraints 100." in note
    assert "Estimated cost" in note
    assert "$0.50" in note
    report = render_report(records, cap_usd=0.50)
    assert f"Run `demo` on `{DEFAULT_MODEL}`." in report
    assert "| Step-by-step | 0 | 0/0 | 0/0 | 0/0 | n/a | n/a | n/a | $0.00 |" in report
    assert note in report


def test_note_mentions_an_early_stop():
    records = [
        {
            "pattern": "baseline",
            "valid": True,
            "severity_correct": True,
            "category_correct": True,
            "input_tokens": 10,
            "output_tokens": 4,
            "latency_ms": 5,
            "cost_usd": estimate_cost_usd(10, 4),
            "run_id": "stop",
            "model": DEFAULT_MODEL,
        }
    ]
    note = plain_language_note(
        records,
        cap_usd=0.50,
        stopped=BudgetExceeded(1.0, 0.50, already_at_cap=False),
    )
    assert "The run stopped early." in note
    assert "BudgetExceeded:" in note


def test_main_without_a_key_leaves_both_readme_blocks_alone(monkeypatch, tmp_path, capsys):
    readme = _readme(tmp_path)
    monkeypatch.delenv("XAI_API_KEY", raising=False)

    def refuse(**kwargs):
        raise AssertionError("the client must not be built when the key is missing")

    monkeypatch.setattr("ticket_json.OpenAI", refuse)
    code = main(["--readme", str(readme), "--log", str(tmp_path / "patterns.jsonl")])
    assert code == 1
    assert "MissingApiKey:" in capsys.readouterr().out
    text = readme.read_text(encoding="utf-8")
    assert "Not run yet." in text
    assert "Week2 lives." in text
    assert not (tmp_path / "patterns.jsonl").exists()


def test_main_example_leak_sends_nothing_and_leaves_the_readme(monkeypatch, tmp_path, capsys):
    readme = _readme(tmp_path)
    leaked = _copy(ticket_id="syn-copy", subject=EXAMPLES[0].subject)
    monkeypatch.setattr("pattern_tickets.SCORED_TICKETS", (leaked,))
    monkeypatch.setenv("XAI_API_KEY", "test-key")

    def refuse(**kwargs):
        raise AssertionError("the client must not be built when an example leaks")

    monkeypatch.setattr("ticket_json.OpenAI", refuse)
    code = main(["--readme", str(readme), "--log", str(tmp_path / "patterns.jsonl")])
    assert code == 1
    output = capsys.readouterr().out
    assert "ExampleLeak:" in output
    assert "ex-blank-search" in output
    assert "No call was sent." in output
    assert "test-key" not in output
    text = readme.read_text(encoding="utf-8")
    assert "Not run yet." in text
    assert "Week2 lives." in text


def test_main_writes_the_pattern_table_and_keeps_the_week2_block(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    calls = len(SCORED_TICKETS) * len(PATTERNS)
    monkeypatch.setattr(
        "ticket_json.OpenAI",
        lambda **kwargs: FakeClient([(LOW_OTHER, 10, 4)] * calls),
    )
    readme = _readme(tmp_path)
    code = main(
        [
            "--budget",
            "0.50",
            "--log",
            str(tmp_path / "patterns.jsonl"),
            "--readme",
            str(readme),
        ]
    )
    assert code == 0
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("keep")
    assert "Week2 lives." in text
    assert "Not run yet." not in text
    assert "Valid JSON" in text
    assert "What changed" in text
    assert "Severity" in text
    assert "test-key" not in text
    assert "What changed" in capsys.readouterr().out
    assert len(_read_jsonl(tmp_path / "patterns.jsonl")) == calls
    week2 = text.split(WEEK2_START)[1].split(WEEK2_END)[0]
    patterns = text.split(README_START)[1].split(README_END)[0]
    assert "Week2 lives." in week2
    assert "Baseline" in patterns
    assert "Week2 lives." not in patterns


def _week3_block_is_placeholder_or_live_results(patterns: str) -> None:
    """The results block starts as a not-run note and is later replaced by a table.

    Either shape is valid. A later live run must not fail this test, and the
    placeholder must not be required once real numbers are in the file.
    """
    if "Not run yet" in patterns:
        assert "./op-patterns.sh" in patterns
        assert (
            f"{len(SCORED_TICKETS)} synthetic tickets × {len(PATTERNS)} prompt patterns"
            in patterns
        )
        assert "Avg latency (ms)" not in patterns
        return
    assert "What changed" in patterns
    assert "Avg latency (ms)" in patterns
    assert "Valid JSON" in patterns
    assert "Constraints" in patterns
    assert "grok-4.20-0309-non-reasoning" in patterns


def test_week3_results_block_accepts_a_placeholder_and_a_filled_table():
    placeholder = (
        "Not run yet. No live model calls were made.\n"
        f"{len(SCORED_TICKETS)} synthetic tickets × {len(PATTERNS)} prompt patterns\n"
        "./op-patterns.sh\n"
    )
    _week3_block_is_placeholder_or_live_results(placeholder)
    live = (
        "Run `20261129T192150Z` on `grok-4.20-0309-non-reasoning`.\n\n"
        "| Pattern | Calls | Valid JSON | Avg latency (ms) | Cost (USD) |\n"
        "| Constraints | 10 | 10/10 (100%) | 739 | $0.008613 |\n\n"
        "### What changed\n\n"
        "Constraints: JSON 10 of 10.\n"
    )
    _week3_block_is_placeholder_or_live_results(live)


def test_shipped_readme_accepts_week3_results_and_keeps_the_week2_results():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert README_START in text
    assert README_END in text
    assert text.find(README_START) < text.find(README_END)
    week2 = text.split(WEEK2_START)[1].split(WEEK2_END)[0]
    patterns = text.split(README_START)[1].split(README_END)[0]
    _week3_block_is_placeholder_or_live_results(patterns)
    assert "./op-patterns.sh" in text
    assert "20261129T190416Z" in week2
    assert "```mermaid" in text
    for ticket in SCORED_TICKETS:
        assert ticket.ticket_id in text
        assert ticket.subject in text
    for example in EXAMPLES:
        assert example.ticket_id in text
    script = (ROOT / "op-patterns.sh").read_text(encoding="utf-8")
    assert 'op read "op://Personal/xAI API Key/credential"' in script
    assert "patterns_experiment.py" in script
    assert "eval \\$(op signin)" in script
    assert "echo \"$XAI_API_KEY\"" not in script
    assert "echo $XAI_API_KEY" not in script
    mode = (ROOT / "op-patterns.sh").stat().st_mode
    assert mode & stat.S_IXUSR


def _readme(tmp_path: Path) -> Path:
    readme = tmp_path / "README.md"
    readme.write_text(
        "keep\n"
        f"{WEEK2_START}\n\nWeek2 lives.\n\n{WEEK2_END}\n"
        f"{README_START}\n\nNot run yet.\n\n{README_END}\n"
        "keep\n",
        encoding="utf-8",
    )
    return readme

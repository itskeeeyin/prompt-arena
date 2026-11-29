"""Offline tests for ticket JSON parsing, cost, the budget cap, and named failures."""

import json
from types import SimpleNamespace

import pytest

from arena import GROK_MODEL, PRICES
from json_demo import MODEL as JSON_DEMO_MODEL
from model_choice import resolve_model
from ticket_json import (
    CATEGORIES,
    DEFAULT_BUDGET_USD,
    KEY_NAME,
    SEVERITIES,
    SYNTHETIC_TICKET,
    DEFAULT_MODEL,
    MODEL_ENV,
    TOKEN_PRICES_USD_PER_MILLION,
    Budget,
    BudgetExceeded,
    InvalidJsonOutput,
    MissingApiKey,
    ModelCallFailed,
    ModelNotFound,
    SchemaMismatch,
    TicketError,
    answer_identity,
    build_messages,
    classify_ticket,
    estimate_cost_usd,
    execute_call,
    format_usd,
    main,
    parse_ticket_json,
    require_key,
)

GOOD_TICKET = {
    "severity": "high",
    "category": "bug",
    "summary": "The app closes when Settings is opened.",
    "next_step": "Reproduce the crash on app version 4.2.1.",
}
GOOD = json.dumps(GOOD_TICKET)


class FakeClient:
    """Scripted chat client. Records each call and never touches the network."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        content, input_tokens, output_tokens = reply
        usage = None
        if input_tokens is not None or output_tokens is not None:
            usage = SimpleNamespace(prompt_tokens=input_tokens, completion_tokens=output_tokens)
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def _read_jsonl(path):
    text = path.read_text(encoding="utf-8").strip()
    assert text
    return [json.loads(line) for line in text.splitlines()]


def test_prices_match_the_published_grok_rates_and_the_arena():
    # Short-context rates from https://docs.x.ai/developers/models/grok-4.20-non-reasoning
    assert DEFAULT_MODEL == "grok-4.20-0309-non-reasoning"
    assert JSON_DEMO_MODEL == DEFAULT_MODEL
    assert GROK_MODEL == DEFAULT_MODEL
    assert TOKEN_PRICES_USD_PER_MILLION == {"input": 1.25, "output": 2.50}
    assert TOKEN_PRICES_USD_PER_MILLION["input"] == PRICES[GROK_MODEL][0]
    assert TOKEN_PRICES_USD_PER_MILLION["output"] == PRICES[GROK_MODEL][1]
    assert DEFAULT_BUDGET_USD == 0.50


def test_cost_of_a_million_tokens_matches_the_rate_card():
    assert estimate_cost_usd(1_000_000, 0) == pytest.approx(1.25)
    assert estimate_cost_usd(0, 1_000_000) == pytest.approx(2.50)
    assert estimate_cost_usd(0, 0) == pytest.approx(0.0)


def test_cost_uses_the_arena_formula():
    input_tokens, output_tokens = 500, 100
    prices = TOKEN_PRICES_USD_PER_MILLION
    expected = (input_tokens * prices["input"] + output_tokens * prices["output"]) / 1_000_000
    assert estimate_cost_usd(input_tokens, output_tokens) == pytest.approx(expected)
    assert format_usd(expected) == "$0.000875"


def test_cost_rejects_negative_or_non_integer_counts():
    with pytest.raises(ValueError):
        estimate_cost_usd(-1, 0)
    with pytest.raises(ValueError):
        estimate_cost_usd(1, -5)
    with pytest.raises(ValueError):
        estimate_cost_usd(True, 1)  # bool is an int subclass and is not a token count
    with pytest.raises(ValueError):
        estimate_cost_usd(1.5, 1)


def test_format_usd_keeps_small_costs_visible():
    assert format_usd(0.5) == "$0.50"
    assert format_usd(1) == "$1.00"
    assert format_usd(0) == "$0.00"
    assert format_usd(estimate_cost_usd(500, 100)) == "$0.000875"


def test_parse_valid_ticket_json():
    assert parse_ticket_json(GOOD) == GOOD_TICKET


def test_parse_accepts_json_inside_markdown_fences():
    fenced = "```json\n" + GOOD + "\n```"
    assert parse_ticket_json(fenced)["category"] == "bug"


def test_parse_normalizes_enum_case_and_whitespace():
    raw = json.dumps({**GOOD_TICKET, "severity": "  High  ", "summary": "  Crash.  "})
    parsed = parse_ticket_json(raw)
    assert parsed["severity"] == "high"
    assert parsed["summary"] == "Crash."


def test_invalid_json_raises_invalid_json_output():
    with pytest.raises(InvalidJsonOutput) as info:
        parse_ticket_json("Sure, here is the ticket: high / bug")
    message = str(info.value)
    assert message.startswith("InvalidJsonOutput:")
    assert "not valid JSON" in message
    assert "JSONL" in message


def test_json_that_is_not_an_object_is_invalid_json_output():
    with pytest.raises(InvalidJsonOutput) as info:
        parse_ticket_json("[1, 2, 3]")
    assert "not an object" in str(info.value)

    with pytest.raises(InvalidJsonOutput):
        parse_ticket_json('"just a string"')


@pytest.mark.parametrize(
    "payload, fragment",
    [
        ({}, "missing"),
        ({"severity": "high", "category": "bug", "summary": "Crash."}, "missing next_step"),
        (
            {**GOOD_TICKET, "severity": "urgent"},
            "severity must be one of",
        ),
        (
            {**GOOD_TICKET, "category": "outage"},
            "category must be one of",
        ),
        ({**GOOD_TICKET, "summary": "   "}, "summary must be a non-empty string"),
        ({**GOOD_TICKET, "next_step": 12}, "next_step must be a string"),
        ({**GOOD_TICKET, "severity": 1}, "severity must be a string"),
        ({**GOOD_TICKET, "extra": "nope"}, "unexpected field"),
    ],
)
def test_schema_mismatch_names_the_broken_field(payload, fragment):
    with pytest.raises(SchemaMismatch) as info:
        parse_ticket_json(json.dumps(payload))
    message = str(info.value)
    assert message.startswith("SchemaMismatch:")
    assert fragment in message
    assert "severity, category, summary, next_step" in message


def test_allowed_values_are_the_ones_the_prompt_asks_for():
    assert SEVERITIES == ("low", "medium", "high", "critical")
    assert CATEGORIES == ("bug", "billing", "account", "how_to", "other")


def test_answer_identity_ignores_case_and_spacing():
    left = dict(GOOD_TICKET)
    right = {
        **GOOD_TICKET,
        "summary": "THE APP CLOSES WHEN SETTINGS IS OPENED.",
        "next_step": "reproduce   the crash on app version 4.2.1.",
    }
    assert answer_identity(left) == answer_identity(right)
    changed = {**GOOD_TICKET, "severity": "low"}
    assert answer_identity(left) != answer_identity(changed)


def test_messages_label_the_ticket_as_synthetic_and_split_the_system_role():
    with_system = build_messages(SYNTHETIC_TICKET, system_prompt=True)
    without_system = build_messages(SYNTHETIC_TICKET, system_prompt=False)

    assert with_system[0]["role"] == "system"
    assert "synthetic" in with_system[0]["content"].lower()
    assert "severity" in with_system[0]["content"]
    assert with_system[1]["role"] == "user"
    assert "synthetic" in with_system[1]["content"].lower()
    assert "Settings" in with_system[1]["content"]

    assert [item["role"] for item in without_system] == ["user"]
    assert "severity" in without_system[0]["content"]
    assert "synthetic" in without_system[0]["content"].lower()
    blob = json.dumps(with_system).lower() + json.dumps(without_system).lower()
    for banned in ("recruiter", "resume", "job hunt", "hiring"):
        assert banned not in blob


def test_missing_api_key_names_the_variable(monkeypatch):
    monkeypatch.delenv(KEY_NAME, raising=False)
    with pytest.raises(MissingApiKey) as info:
        require_key()
    message = str(info.value)
    assert message.startswith("MissingApiKey:")
    assert "XAI_API_KEY" in message
    assert "op-ticket.sh" in message


def test_main_missing_key_does_not_build_a_client(monkeypatch, capsys):
    monkeypatch.delenv(KEY_NAME, raising=False)

    def refuse(**kwargs):
        raise AssertionError("the client must not be built when the key is missing")

    monkeypatch.setattr("ticket_json.OpenAI", refuse)
    assert main([]) == 1
    assert "MissingApiKey:" in capsys.readouterr().out


def test_model_call_failed_names_the_cause_and_is_logged(tmp_path, monkeypatch):
    monkeypatch.setattr("ticket_json.time.perf_counter", iter([10.0, 10.4]).__next__)
    client = FakeClient([RuntimeError("connection reset")])
    log_path = tmp_path / "calls.jsonl"
    with pytest.raises(ModelCallFailed) as info:
        classify_ticket(client, Budget(cap_usd=0.50), log_path=log_path, run_id="model-fail")
    message = str(info.value)
    assert message.startswith("ModelCallFailed:")
    assert "connection reset" in message
    assert DEFAULT_MODEL in message
    record = _read_jsonl(log_path)[0]
    assert record["valid"] is False
    assert record["input_tokens"] is None
    assert record["output_tokens"] is None
    assert record["cost_usd"] is None
    assert record["latency_ms"] == 400
    assert record["data"] == "synthetic"
    assert "ModelCallFailed" in record["error"]
    assert record["cost_usd"] is None


def test_model_call_redacts_the_api_key(monkeypatch, tmp_path):
    monkeypatch.setenv(KEY_NAME, "sk-test-secret-value")
    client = FakeClient([RuntimeError("rejected sk-test-secret-value")])
    log_path = tmp_path / "calls.jsonl"
    with pytest.raises(ModelCallFailed) as info:
        classify_ticket(client, Budget(), log_path=log_path)
    assert "sk-test-secret-value" not in str(info.value)
    assert "[redacted]" in str(info.value)
    assert "sk-test-secret-value" not in log_path.read_text(encoding="utf-8")


def test_missing_token_counts_are_model_call_failed_and_do_not_spend(tmp_path):
    client = FakeClient([("{}", None, None)])
    budget = Budget(cap_usd=0.50)
    log_path = tmp_path / "calls.jsonl"
    with pytest.raises(ModelCallFailed) as info:
        classify_ticket(client, budget, log_path=log_path)
    assert "token counts" in str(info.value)
    assert budget.spent_usd == 0
    record = _read_jsonl(log_path)[0]
    assert record["cost_usd"] is None
    assert record["input_tokens"] is None


def test_successful_call_logs_tokens_latency_and_cost(tmp_path, monkeypatch):
    monkeypatch.setattr("ticket_json.time.perf_counter", iter([5.0, 5.25]).__next__)
    client = FakeClient([(GOOD, 120, 40)])
    budget = Budget(cap_usd=0.50)
    log_path = tmp_path / "runs" / "calls.jsonl"
    ticket = classify_ticket(
        client,
        budget,
        temperature=0.0,
        system_prompt=True,
        log_path=log_path,
        run_id="one",
    )
    assert ticket == GOOD_TICKET
    assert client.calls[0]["model"] == DEFAULT_MODEL
    assert client.calls[0]["temperature"] == 0.0
    assert client.calls[0]["messages"][0]["role"] == "system"
    record = _read_jsonl(log_path)[0]
    assert record["input_tokens"] == 120
    assert record["output_tokens"] == 40
    assert record["latency_ms"] == 250
    assert record["cost_usd"] == pytest.approx(estimate_cost_usd(120, 40))
    assert record["valid"] is True
    assert record["error"] is None
    assert record["data"] == "synthetic"
    assert record["sample"] == "synthetic-settings-crash"
    assert record["model"] == DEFAULT_MODEL
    assert record["price_usd_per_million"] == TOKEN_PRICES_USD_PER_MILLION
    assert record["ticket"]["severity"] == "high"
    assert budget.spent_usd == pytest.approx(record["cost_usd"])


def test_invalid_json_from_the_model_is_logged_then_raised(tmp_path):
    client = FakeClient([("not json at all", 80, 10)])
    budget = Budget(cap_usd=0.50)
    log_path = tmp_path / "calls.jsonl"
    with pytest.raises(InvalidJsonOutput):
        classify_ticket(client, budget, log_path=log_path, system_prompt=False)
    record = _read_jsonl(log_path)[0]
    assert record["valid"] is False
    assert record["input_tokens"] == 80
    assert record["output_tokens"] == 10
    assert record["cost_usd"] == pytest.approx(estimate_cost_usd(80, 10))
    assert record["latency_ms"] >= 0
    assert "InvalidJsonOutput" in record["error"]
    assert record["raw"] == "not json at all"
    assert record["system_prompt"] is False
    assert budget.spent_usd == pytest.approx(record["cost_usd"])


def test_schema_mismatch_from_the_model_is_logged_then_raised(tmp_path):
    payload = json.dumps({"severity": "urgent", "category": "bug", "summary": "Crash.", "next_step": "Look."})
    client = FakeClient([(payload, 90, 20)])
    log_path = tmp_path / "calls.jsonl"
    with pytest.raises(SchemaMismatch) as info:
        classify_ticket(client, Budget(cap_usd=0.50), log_path=log_path)
    assert "urgent" in str(info.value)
    record = _read_jsonl(log_path)[0]
    assert record["valid"] is False
    assert record["cost_usd"] == pytest.approx(estimate_cost_usd(90, 20))
    assert "SchemaMismatch" in record["error"]


def test_long_raw_reply_is_truncated_in_the_log(tmp_path):
    client = FakeClient([("x" * 5000, 10, 10)])
    log_path = tmp_path / "calls.jsonl"
    with pytest.raises(InvalidJsonOutput):
        classify_ticket(client, Budget(cap_usd=0.50), log_path=log_path)
    raw = _read_jsonl(log_path)[0]["raw"]
    assert raw.endswith(" [truncated]")
    assert len(raw) < 5000


def test_budget_blocks_a_new_call_once_spend_has_reached_the_cap():
    budget = Budget(cap_usd=0.50, spent_usd=0.50)
    with pytest.raises(BudgetExceeded) as info:
        budget.ensure_can_call()
    message = str(info.value)
    assert message.startswith("BudgetExceeded:")
    assert "$0.50" in message
    assert "stopped" in message
    assert budget.spent_usd == pytest.approx(0.50)


def test_budget_charge_stops_when_the_call_crosses_the_cap():
    budget = Budget(cap_usd=0.50)
    budget.charge(0.40)
    with pytest.raises(BudgetExceeded) as info:
        budget.charge(0.20)
    assert budget.spent_usd == pytest.approx(0.60)
    assert "$0.60" in str(info.value)
    assert "$0.50" in str(info.value)


def test_budget_allows_spend_that_lands_exactly_on_the_cap():
    budget = Budget(cap_usd=0.50)
    budget.charge(0.50)
    assert budget.spent_usd == pytest.approx(0.50)
    with pytest.raises(BudgetExceeded):
        budget.ensure_can_call()


def test_a_call_over_the_cap_is_logged_and_no_second_request_is_sent(tmp_path):
    client = FakeClient(
        [
            (GOOD, 800_000, 0),
            (GOOD, 1, 1),
        ]
    )
    budget = Budget(cap_usd=0.50)
    log_path = tmp_path / "calls.jsonl"
    with pytest.raises(BudgetExceeded) as info:
        classify_ticket(client, budget, log_path=log_path)
    assert "BudgetExceeded:" in str(info.value)
    assert "$1.00" in str(info.value)
    assert len(client.calls) == 1
    assert budget.spent_usd == pytest.approx(1.0)
    record = _read_jsonl(log_path)[0]
    assert record["cost_usd"] == pytest.approx(1.0)
    assert record["valid"] is True
    assert "BudgetExceeded" in record["error"]
    with pytest.raises(BudgetExceeded):
        classify_ticket(client, budget, log_path=log_path)
    assert len(client.calls) == 1
    assert len(_read_jsonl(log_path)) == 1


def test_cap_of_zero_sends_no_request(tmp_path):
    client = FakeClient([(GOOD, 1, 1)])
    with pytest.raises(BudgetExceeded):
        execute_call(client, Budget(cap_usd=0), log_path=tmp_path / "calls.jsonl")
    assert client.calls == []
    assert not (tmp_path / "calls.jsonl").exists()


def test_main_prints_the_ticket_json(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(KEY_NAME, "test-key")
    client = FakeClient([(GOOD, 15, 8)])
    monkeypatch.setattr("ticket_json.OpenAI", lambda **kwargs: client)
    code = main(["--log", str(tmp_path / "calls.jsonl"), "--temperature", "0"])
    assert code == 0
    output = capsys.readouterr().out
    assert '"severity": "high"' in output
    assert "test-key" not in output
    assert "Logged to" in output


class _NotFound(Exception):
    status_code = 404

    def __str__(self) -> str:
        return "Error code: 404"


def test_model_not_found_names_the_model_and_how_to_override(tmp_path):
    client = FakeClient([_NotFound()])
    log_path = tmp_path / "calls.jsonl"
    with pytest.raises(ModelNotFound) as info:
        classify_ticket(client, Budget(cap_usd=0.50), log_path=log_path, model="grok-build-0.1")
    message = str(info.value)
    assert message.startswith("ModelNotFound:")
    assert "grok-build-0.1" in message
    assert "--model" in message
    assert MODEL_ENV in message
    assert DEFAULT_MODEL in message
    assert "https://docs.x.ai/developers/models" in message
    record = _read_jsonl(log_path)[0]
    assert record["model"] == "grok-build-0.1"
    assert record["valid"] is False
    assert "ModelNotFound" in record["error"]
    assert len(client.calls) == 1


def test_model_flag_beats_the_env_var(monkeypatch):
    monkeypatch.setenv(MODEL_ENV, "from-env")
    assert resolve_model(None) == "from-env"
    assert resolve_model("  from-flag  ") == "from-flag"
    assert resolve_model("   ") == "from-env"
    monkeypatch.delenv(MODEL_ENV, raising=False)
    assert resolve_model(None) == DEFAULT_MODEL


def test_env_var_selects_the_model_sent_to_the_api(monkeypatch, tmp_path):
    monkeypatch.setenv(MODEL_ENV, "grok-4.3")
    client = FakeClient([(GOOD, 10, 4)])
    classify_ticket(client, Budget(cap_usd=0.50), log_path=tmp_path / "calls.jsonl")
    assert client.calls[0]["model"] == "grok-4.3"


def test_every_failure_class_is_a_ticket_error():
    samples = [
        MissingApiKey(),
        ModelCallFailed("timeout"),
        ModelNotFound("grok-build-0.1"),
        InvalidJsonOutput("the text is not valid JSON"),
        SchemaMismatch("missing summary"),
        BudgetExceeded(0.6, 0.5, already_at_cap=False),
    ]
    names = [type(sample).__name__ for sample in samples]
    assert names == [
        "MissingApiKey",
        "ModelCallFailed",
        "ModelNotFound",
        "InvalidJsonOutput",
        "SchemaMismatch",
        "BudgetExceeded",
    ]
    for sample in samples:
        assert isinstance(sample, TicketError)
        assert str(sample).startswith(type(sample).__name__ + ":")
        assert sample.args[0]

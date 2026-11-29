"""Offline tests for the 2x2 ticket experiment. No network and no API key."""

import json
from pathlib import Path

import pytest

from test_ticket_json import GOOD, GOOD_TICKET, FakeClient
from ticket_experiment import (
    DEFAULT_REPEATS,
    README_END,
    README_START,
    TEMPERATURES,
    iter_grid,
    main,
    plain_language_note,
    render_report,
    run_experiment,
    update_readme,
)
from ticket_json import (
    DEFAULT_MODEL,
    Budget,
    BudgetExceeded,
    ModelCallFailed,
    ModelNotFound,
    estimate_cost_usd,
)

ROOT = Path(__file__).resolve().parent


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_default_grid_is_two_temperatures_with_and_without_a_system_prompt():
    assert TEMPERATURES == (0.0, 1.0)
    assert DEFAULT_REPEATS == 3
    calls = list(iter_grid(1))
    assert calls == [
        (0.0, False),
        (0.0, True),
        (1.0, False),
        (1.0, True),
    ]
    assert len(list(iter_grid(3))) == 12


def test_repeats_must_be_at_least_one():
    with pytest.raises(ValueError):
        list(iter_grid(0))


def test_grid_sends_each_cell_the_requested_number_of_times(tmp_path):
    client = FakeClient([(GOOD, 100, 20)] * 8)
    log_path = tmp_path / "experiment.jsonl"
    records, stopped = run_experiment(
        client,
        Budget(cap_usd=0.50),
        repeats=2,
        log_path=log_path,
        run_id="grid",
    )
    assert stopped is None
    assert len(records) == 8
    assert len(_read_jsonl(log_path)) == 8
    temperatures = [call["temperature"] for call in client.calls]
    system_first = [call["messages"][0]["role"] == "system" for call in client.calls]
    assert temperatures == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    assert system_first == [False, False, True, True, False, False, True, True]
    assert all(record["run_id"] == "grid" for record in records)
    assert all(record["data"] == "synthetic" for record in records)
    assert all(record["latency_ms"] >= 0 for record in records)
    assert records[0]["cost_usd"] == pytest.approx(estimate_cost_usd(100, 20))


def test_invalid_json_and_schema_mismatch_do_not_stop_the_grid(tmp_path):
    bad_schema = json.dumps({**GOOD_TICKET, "severity": "urgent"})
    replies = [("nope", 11, 3), (bad_schema, 12, 4), (GOOD, 13, 5), (GOOD, 14, 6)]
    client = FakeClient(replies)
    records, stopped = run_experiment(
        client,
        Budget(cap_usd=0.50),
        repeats=1,
        log_path=tmp_path / "experiment.jsonl",
        run_id="keep-going",
    )
    assert stopped is None
    assert len(client.calls) == 4
    assert [record["valid"] for record in records] == [False, False, True, True]
    assert "InvalidJsonOutput" in records[0]["error"]
    assert "SchemaMismatch" in records[1]["error"]
    assert records[0]["input_tokens"] == 11
    assert records[1]["cost_usd"] == pytest.approx(estimate_cost_usd(12, 4))


def test_budget_cap_stops_the_run_after_the_call_that_crosses_it(tmp_path):
    client = FakeClient([(GOOD, 800_000, 0)] * 6)
    records, stopped = run_experiment(
        client,
        Budget(cap_usd=0.50),
        repeats=3,
        log_path=tmp_path / "experiment.jsonl",
        run_id="over",
    )
    assert isinstance(stopped, BudgetExceeded)
    assert "$1.00" in str(stopped)
    assert "$0.50" in str(stopped)
    assert "stopped" in str(stopped)
    assert len(client.calls) == 1
    assert len(records) == 1
    assert records[0]["cost_usd"] == pytest.approx(1.0)
    assert "BudgetExceeded" in records[0]["error"]
    report = render_report(records, cap_usd=0.50, stopped=stopped)
    assert "| 0.0 | no | 1 | 1/1 (100%) | 1 of 1 |" in report
    assert "| 0.0 | yes | 0 | 0/0 | n/a |" in report
    assert "The run stopped early." in report


def test_exact_cap_blocks_the_next_call_before_it_is_sent(tmp_path):
    client = FakeClient([(GOOD, 400_000, 0), (GOOD, 1, 1)])
    records, stopped = run_experiment(
        client,
        Budget(cap_usd=0.50),
        repeats=2,
        log_path=tmp_path / "experiment.jsonl",
        run_id="exact",
    )
    assert len(client.calls) == 1
    assert len(records) == 1
    assert records[0]["error"] is None
    assert isinstance(stopped, BudgetExceeded)
    assert "already" in str(stopped)


def test_zero_cap_logs_nothing(tmp_path):
    client = FakeClient([(GOOD, 10, 4)])
    log_path = tmp_path / "experiment.jsonl"
    records, stopped = run_experiment(client, Budget(cap_usd=0), repeats=3, log_path=log_path)
    assert records == []
    assert client.calls == []
    assert isinstance(stopped, BudgetExceeded)
    assert not log_path.exists()
    report = render_report(records, cap_usd=0, stopped=stopped)
    assert "No calls were logged." in report
    assert "BudgetExceeded" in report


def test_model_not_found_stops_the_grid(tmp_path):
    class NotFound(Exception):
        status_code = 404

    client = FakeClient([NotFound("Error code: 404"), (GOOD, 10, 4)])
    records, stopped = run_experiment(
        client,
        Budget(cap_usd=0.50),
        repeats=1,
        log_path=tmp_path / "experiment.jsonl",
        model="grok-build-0.1",
    )
    assert isinstance(stopped, ModelNotFound)
    assert "grok-build-0.1" in str(stopped)
    assert "--model" in str(stopped)
    assert "PROMPT_ARENA_MODEL" in str(stopped)
    assert len(client.calls) == 1
    assert client.calls[0]["model"] == "grok-build-0.1"
    assert len(records) == 1
    assert records[0]["model"] == "grok-build-0.1"


def test_experiment_sends_the_override_model(tmp_path):
    client = FakeClient([(GOOD, 10, 4)] * 4)
    records, stopped = run_experiment(
        client,
        Budget(cap_usd=0.50),
        repeats=1,
        log_path=tmp_path / "experiment.jsonl",
        model="grok-4.3",
    )
    assert stopped is None
    assert {call["model"] for call in client.calls} == {"grok-4.3"}
    assert {record["model"] for record in records} == {"grok-4.3"}


def test_model_call_failure_stops_the_grid(tmp_path):
    client = FakeClient([RuntimeError("timed out"), (GOOD, 10, 4)])
    records, stopped = run_experiment(
        client,
        Budget(cap_usd=0.50),
        repeats=1,
        log_path=tmp_path / "experiment.jsonl",
    )
    assert isinstance(stopped, ModelCallFailed)
    assert "timed out" in str(stopped)
    assert len(client.calls) == 1
    assert len(records) == 1
    assert records[0]["input_tokens"] is None


def _sample(temperature, system_prompt, summary, *, valid=True):
    ticket = {**GOOD_TICKET, "summary": summary} if valid else None
    return {
        "temperature": temperature,
        "system_prompt": system_prompt,
        "input_tokens": 100,
        "output_tokens": 50,
        "latency_ms": 300,
        "cost_usd": estimate_cost_usd(100, 50),
        "valid": valid,
        "ticket": ticket,
        "run_id": "demo",
        "error": None if valid else "InvalidJsonOutput: example",
    }


def test_report_table_covers_validity_variation_tokens_latency_and_cost():
    records = [
        _sample(0.0, False, "The app closes on Settings.", valid=False),
        _sample(0.0, False, "The app closes on Settings."),
        _sample(0.0, True, "The app closes on Settings."),
        _sample(1.0, False, "Settings crashes after the update.", valid=False),
        _sample(1.0, False, "Settings crashes after the update."),
        _sample(1.0, True, "The settings screen closes the app."),
        _sample(1.0, True, "Opening settings kills the app."),
    ]
    report = render_report(records, cap_usd=0.50)
    for column in (
        "Valid JSON",
        "Variation",
        "Avg input tokens",
        "Avg output tokens",
        "Avg latency (ms)",
        "Cost (USD)",
    ):
        assert column in report
    assert "| 0.0 | no | 2 | 1/2 (50%) | 1 of 1 |" in report
    assert "| 0.0 | yes | 1 | 1/1 (100%) | 1 of 1 |" in report
    assert "| 1.0 | no | 2 | 1/2 (50%) | 1 of 1 |" in report
    assert "| 1.0 | yes | 2 | 2/2 (100%) | 2 of 2 |" in report
    assert "100" in report  # average input tokens
    assert "50" in report
    assert "300" in report
    assert "### What changed" in report
    assert f"Run `demo` on `{DEFAULT_MODEL}`." in report
    note = plain_language_note(records, cap_usd=0.50, stopped=None)
    assert "System prompt on: 3 of 3 replies were valid JSON (100%)." in note
    assert "System prompt off: 2 of 4 replies were valid JSON (50%)." in note
    assert "Temperature 0.0: 1 distinct answer out of 2 valid replies, so the valid replies agreed." in note
    assert "Temperature 1.0: 3 distinct answers out of 3 valid replies, so every valid reply was different." in note
    assert "$0.50" in note
    assert "Estimated cost" in note
    assert note in report


def test_note_mentions_an_early_stop():
    records = [_sample(0.0, False, "The app closes on Settings.")]
    note = plain_language_note(
        records,
        cap_usd=0.50,
        stopped=BudgetExceeded(1.0, 0.50, already_at_cap=False),
    )
    assert "The run stopped early." in note
    assert "BudgetExceeded:" in note


def test_update_readme_replaces_only_the_marked_block(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        "Intro stays.\n\n"
        f"{README_START}\n\nNot run yet.\n\n{README_END}\n\n"
        "Tail stays.\n",
        encoding="utf-8",
    )
    update_readme(readme, "Run `demo`.\n\n| Temperature | Valid JSON |\n| --- | --- |\n| 0.0 | 1/1 (100%) |")
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("Intro stays.")
    assert "Tail stays." in text
    assert "Not run yet." not in text
    assert "Valid JSON" in text
    assert text.index(README_START) < text.index("Valid JSON") < text.index(README_END)


def test_main_without_a_key_leaves_the_readme_alone(monkeypatch, tmp_path, capsys):
    readme = tmp_path / "README.md"
    readme.write_text(f"{README_START}\n\nNot run yet.\n\n{README_END}\n", encoding="utf-8")
    monkeypatch.delenv("XAI_API_KEY", raising=False)

    def refuse(**kwargs):
        raise AssertionError("the client must not be built when the key is missing")

    monkeypatch.setattr("ticket_json.OpenAI", refuse)
    code = main(["--readme", str(readme), "--log", str(tmp_path / "experiment.jsonl")])
    assert code == 1
    assert "MissingApiKey:" in capsys.readouterr().out
    assert "Not run yet." in readme.read_text(encoding="utf-8")
    assert not (tmp_path / "experiment.jsonl").exists()


def test_main_writes_the_comparison_into_the_marked_block(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.setattr("ticket_json.OpenAI", lambda **kwargs: FakeClient([(GOOD, 10, 4)] * 4))
    readme = tmp_path / "README.md"
    readme.write_text(
        f"keep\n{README_START}\n\nNot run yet.\n\n{README_END}\nkeep\n",
        encoding="utf-8",
    )
    code = main(
        [
            "--repeats",
            "1",
            "--budget",
            "0.50",
            "--log",
            str(tmp_path / "experiment.jsonl"),
            "--readme",
            str(readme),
        ]
    )
    assert code == 0
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("keep")
    assert text.endswith("keep\n")
    assert "Not run yet." not in text
    assert "Valid JSON" in text
    assert "What changed" in text
    assert "test-key" not in text
    assert "What changed" in capsys.readouterr().out
    assert len(_read_jsonl(tmp_path / "experiment.jsonl")) == 4


def test_shipped_readme_has_a_slot_for_the_results_table():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert README_START in text
    assert README_END in text
    assert text.find(README_START) < text.find(README_END)
    assert "```mermaid" in text
    assert "ticket_json.py" in text
    assert "ticket_experiment.py" in text

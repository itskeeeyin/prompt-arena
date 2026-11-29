# prompt-arena

Send one prompt to two LLM APIs, Grok (xAI) and Gemini (Google), and compare the answers side by side: the text, how long each took, how many tokens were used, and the estimated cost.

## Where this fits

![M2: LLM basics + one tool call, with the prompt-arena project](m2_graphic.png)

```
Grok (grok-4.20-0309-non-reasoning)         Gemini (gemini-3.5-flash-lite)
----------------------------------------    ----------------------------------------
<answer>                                    <answer>

Time: 2.27s                                 Time: 0.96s
Input tokens: ...                           Input tokens: ...
Output tokens: ...                          Output tokens: ...
Cost: $...                                  Cost: $...
```

## Files

| File | What it does |
| --- | --- |
| `arena.py` | The live comparison. Asks both models the same question and prints the results side by side. |
| `test_arena.py` | Offline tests for `arena.py`. They use fake answers, so no network and no keys are needed. |
| `json_demo.py` | Gets reliable JSON out of Grok: parses the reply, and retries once with a stricter prompt if it isn't valid JSON. |
| `test_json_demo.py` | Offline tests for `json_demo.py` (valid JSON, JSON in markdown fences, invalid JSON that triggers the retry). |
| `ticket_json.py` | Sends one synthetic support ticket to Grok, checks the JSON, and appends tokens, latency, and cost to `runs/calls.jsonl`. |
| `ticket_experiment.py` | Runs that ticket at two temperatures, with and without a system prompt, and writes the comparison into this README. |
| `test_ticket_json.py` | Offline tests for parsing, cost, the budget cap, and each ticket failure. |
| `test_ticket_experiment.py` | Offline tests for the 2×2 grid, the comparison table, and the README update. |
| `model_choice.py` | The default Grok model id, and how `PROMPT_ARENA_MODEL` / `--model` override it. |
| `op-arena.sh` | Launcher that reads both keys from 1Password and runs `arena.py`. |
| `op-ticket.sh` | Launcher that reads the xAI key from 1Password and runs the ticket experiment. |
| `pattern_tickets.py` | Ten labeled synthetic tickets, plus three few-shot examples that are not scored. |
| `patterns_experiment.py` | Runs five prompt patterns on those tickets and writes the comparison into this README. |
| `test_patterns_experiment.py` | Offline tests for scoring, prompt building, the leak check, and the budget cap. |
| `op-patterns.sh` | Launcher that reads the xAI key from 1Password and runs the pattern experiment. |

## Setup

You need Python 3.10 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install openai google-genai pytest
```

Then give the scripts your two API keys. Keys are read from environment variables and are never printed. Don't commit them.

**Option A: environment variables** (set in the same Terminal tab you run from):

```bash
export XAI_API_KEY="your-xai-key"
export GOOGLE_API_KEY="your-google-key"
```

**Option B: 1Password.** Install the [1Password CLI](https://developer.1password.com/docs/cli/), sign in with `eval $(op signin)`, and store each key as an item named `xAI API Key` and `Google API Key` in a vault called `Personal`, in a field called `credential`. `op-arena.sh` reads both items with `op read`. `op-ticket.sh` and `op-patterns.sh` read the xAI item the same way.

## Run

```bash
./op-arena.sh                      # keys from 1Password
.venv/bin/python arena.py          # keys from environment variables
.venv/bin/python arena.py "Your own prompt here"
.venv/bin/python json_demo.py      # reliable JSON demo (needs XAI_API_KEY)
```

## Run the tests

```bash
.venv/bin/python -m pytest
.venv/bin/python -m pytest test_arena.py
.venv/bin/python -m pytest test_json_demo.py
.venv/bin/python -m pytest test_ticket_json.py test_ticket_experiment.py test_patterns_experiment.py
```

## Week 2: one synthetic ticket, as JSON

This part sends a made-up support ticket to Grok and asks for four fields:

| Field | What it is |
| --- | --- |
| `severity` | `low`, `medium`, `high`, or `critical` |
| `category` | `bug`, `billing`, `account`, `how_to`, or `other` |
| `summary` | one short sentence |
| `next_step` | one short sentence about what to do next |

The ticket is practice data. The prompt, the log, and the sample id `synthetic-settings-crash` all say so. It is a mobile-app bug: Settings closes the app. There is no real customer.

`ticket_json.py` reuses the fence-stripping parser in `json_demo.py`. It does not retry. The first reply is the one that gets scored, which is what the experiment needs. `json_demo.py` is still the place that shows the "try once more, stricter" pattern.

### The path of one call

```mermaid
flowchart TD
  ticket["Synthetic ticket"] --> budget{"Under the 0.50 dollar cap?"}
  budget -->|no| stopCap["BudgetExceeded"]
  budget -->|yes| chat["Chat request to Grok"]
  chat -->|call fails| failed["ModelCallFailed"]
  chat -->|reply| measure["Record tokens, latency, cost"]
  measure --> parsed{"JSON object?"}
  parsed -->|no| bad["InvalidJsonOutput"]
  parsed -->|yes| schema{"Schema matches?"}
  schema -->|no| mismatch["SchemaMismatch"]
  schema -->|yes| fields["severity, category, summary, next_step"]
  measure --> log["Append one JSONL line in runs/"]
  failed --> log
  bad --> log
  mismatch --> log
  fields --> log
  log --> nextCall["Next call, or stop if this call crossed the cap"]
```

Follow the arrows. The ticket goes out only while the running total is under the cap. The reply comes back. The script writes one log line for that call, whether or not the JSON was valid. Then it either makes another call or stops.

A log line looks like this. These numbers are placeholders, so you can see the shape. They are not a live result.

```json
{"cost_usd": 0.00018, "data": "synthetic", "input_tokens": 120, "latency_ms": 640, "output_tokens": 40, "valid": true}
```

Cost is `(input tokens × input price + output tokens × output price) / 1,000,000`. The prices live in one place, `TOKEN_PRICES_USD_PER_MILLION` in `ticket_json.py`: **$1.25 per million input tokens** and **$2.50 per million output tokens**. Those are the short-context rates (prompt under 200,000 tokens) xAI publishes for `grok-4.20-0309-non-reasoning` on the [model card](https://docs.x.ai/developers/models/grok-4.20-non-reasoning) and on the [pricing page](https://docs.x.ai/developers/pricing). Cached input ($0.20) and the long-context rates are not applied. The same two numbers are in `arena.PRICES`. Prices change; check those pages before you trust a total.

The default model is `grok-4.20-0309-non-reasoning` (`model_choice.py`). It is a fast non-reasoning chat model, tied for the lowest text rate on that page, and it accepts a system prompt and a temperature. `grok-build-0.1` now returns 404, so it is no longer the default. xAI accepts temperature from 0 to 2 and samples anything above 1 as 1. This grid still uses 0.0 and 1.0.

Override the model for one run:

```bash
./op-ticket.sh --model grok-4.3
PROMPT_ARENA_MODEL=grok-4.3 ./op-ticket.sh
.venv/bin/python ticket_json.py --model grok-4.3
.venv/bin/python arena.py --model grok-4.3
```

The dollar estimate keeps using `TOKEN_PRICES_USD_PER_MILLION` even when you override the model. Those rates match the default model only.

The hard cap is `DEFAULT_BUDGET_USD = 0.50`. A call that would pass the cap is still logged (the money is already spent), and the next call is not sent. The failure name is `BudgetExceeded`.

### Two knobs: temperature and a system prompt

Temperature is how far the model may wander from its most likely wording. `0.0` stays on that wording. `1.0` may pick a different wording each time.

The system prompt is a separate instruction that sits above the ticket. It says "this is synthetic" and it names the four fields. With the system prompt off, the same instructions sit in the user message, under the ticket. Both versions ask for the same JSON. The grid is there to show what moving those instructions, and turning temperature up, does to the replies.

Each cell runs 3 times by default (12 calls). Change it with `--repeats`.

|  | System prompt off | System prompt on |
| --- | --- | --- |
| Temperature 0.0 | 3 calls | 3 calls |
| Temperature 1.0 | 3 calls | 3 calls |

### Run it

From this folder, with the key in the environment:

```bash
export XAI_API_KEY="your-xai-key"
.venv/bin/python ticket_json.py
.venv/bin/python ticket_experiment.py
```

With the key loaded from 1Password (same item `op-arena.sh` uses):

```bash
./op-ticket.sh once     # one ticket, log in runs/calls.jsonl
./op-ticket.sh          # the 2x2 grid, log in runs/experiment.jsonl
```

`ticket_experiment.py` prints the table and writes it into the results block at the bottom of this section. Open `runs/calls.jsonl` or `runs/experiment.jsonl` to see one JSON object per call: input tokens, output tokens, latency in milliseconds, and estimated cost in USD.

### When a ticket call fails

The class name is the start of the message, so you can jump from the sentence to the cause.

| Failure | When you see it |
| --- | --- |
| `MissingApiKey` | `XAI_API_KEY` is empty. Export it, or use `./op-ticket.sh`. |
| `ModelNotFound` | The API returned 404 for the model id that was sent. The message names that id and how to override it (`--model` or `PROMPT_ARENA_MODEL`). |
| `ModelCallFailed` | The request never came back usable: network, rejected key, empty reply, or no token counts to bill. |
| `InvalidJsonOutput` | The reply is not a JSON object. The raw text is on that log line. |
| `SchemaMismatch` | The reply is JSON, but a field is missing, extra, or not an allowed value. |
| `BudgetExceeded` | Estimated spend reached the cap (default $0.50) and the run stopped. |

`InvalidJsonOutput` and `SchemaMismatch` count as invalid rows and the grid keeps going. `MissingApiKey`, `ModelNotFound`, `ModelCallFailed`, and `BudgetExceeded` stop the run. The arena script further up has its own names (`MISSING_KEY`, `BAD_KEY`, and the rest) and uses `ModelNotFound` for a Grok 404. Those still belong to `arena.py`.

### Ticket experiment results

<!-- ticket-experiment-results:start -->

Run `20261129T190416Z` on `grok-4.20-0309-non-reasoning`.

| Temperature | System prompt | Calls | Valid JSON | Variation | Avg input tokens | Avg output tokens | Avg latency (ms) | Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | no | 3 | 3/3 (100%) | 1 of 3 | 325 | 54 | 899 | $0.001624 |
| 0.0 | yes | 3 | 3/3 (100%) | 2 of 3 | 345 | 59 | 780 | $0.001739 |
| 1.0 | no | 3 | 3/3 (100%) | 2 of 3 | 325 | 53 | 815 | $0.001616 |
| 1.0 | yes | 3 | 3/3 (100%) | 3 of 3 | 345 | 60 | 1000 | $0.001746 |

Total: 12 calls, 12/12 (100%) valid JSON, estimated cost $0.006725.

Valid JSON means the reply parsed and matched the schema (severity, category, summary, next_step). Variation is distinct answers out of valid replies: 1 of 4 means the replies agreed, and 4 of 4 means every reply was different. Cost uses `TOKEN_PRICES_USD_PER_MILLION` in `ticket_json.py`.

### What changed

System prompt on: 6 of 6 replies were valid JSON (100%). System prompt off: 6 of 6 replies were valid JSON (100%). Temperature 0.0: 3 distinct answers out of 6 valid replies, so some valid replies differed. Temperature 1.0: 5 distinct answers out of 6 valid replies, so some valid replies differed. Estimated cost for these calls is $0.006725. The cap for the run is $0.50.

<!-- ticket-experiment-results:end -->

## Week 3: prompting patterns

Week 2 asked for one JSON object. Week 3 keeps that same object and changes only the instructions. The five prompts below all request `severity`, `category`, `summary`, and `next_step`. The call, the JSON check, and the $0.50 cap are the ones in `ticket_json.py`.

A pattern is a way of asking. The ticket does not change. The schema does not change. What changes is the sentence you put in front of the ticket.

| Pattern | What you add | Picture |
| --- | --- | --- |
| Baseline | The task and the four fields. Nothing else. | "Return this JSON." |
| Role | Who is answering. | "You are a senior escalation manager." |
| Few-shot | Two or three finished tickets, then a new one. | Example, example, example, now this one. |
| Step-by-step | An order for the decision. | Impact, then urgency, then the JSON. |
| Constraints | The rules written out. | What each severity means, and a summary under 25 words. |

```mermaid
flowchart TD
  ticket["One synthetic ticket, same four JSON fields"]
  ticket --> baseline["Baseline: task and JSON fields only"]
  ticket --> role["Role: senior escalation manager"]
  ticket --> few["Few-shot: three other finished tickets"]
  ticket --> steps["Step-by-step: impact, then urgency, then the JSON"]
  ticket --> rules["Constraints: severity rules, summary under 25 words"]
  baseline --> score["Score JSON, severity, category, tokens, latency, cost"]
  role --> score
  few --> score
  steps --> score
  rules --> score
```

Read the diagram from the top. One ticket splits into five prompts. Each prompt comes back as JSON. The score is the same for every arrow: did it parse, did the severity match the hand-written label, did the category match, and what did the call cost.

The step-by-step prompt tells the model to think about impact, then urgency. The reply is still only the JSON object. Week 2's parser rejects extra text, so the steps are a way of deciding, not words in the answer. If a model writes the steps out, that reply counts as invalid JSON.

Few-shot looks like this. The examples are other tickets. The last ticket is the one that gets scored.

```
system:    return the JSON, and copy the shape of the examples
user:      worked example (not scored)
assistant: {"severity": "...", "category": "...", "summary": "...", "next_step": "..."}
user:      the ticket to score
```

### The labeled tickets

Ten tickets are scored. The expected severity and category were written by hand, from the rules in `pattern_tickets.py`. Those same rules are the constraints prompt. The text the model sees does not include the expected label.

| Id | Severity | Category | Subject |
| --- | --- | --- | --- |
| `syn-checkout-down` | critical | bug | Checkout fails for every customer |
| `syn-sso-lockout` | critical | account | Company sign-in rejects every employee |
| `syn-double-charge` | high | billing | The card was charged twice for one invoice |
| `syn-settings-crash` | high | bug | The Android app closes on the Settings screen |
| `syn-export-column` | medium | bug | The contact export omits the notes column |
| `syn-tax-line` | medium | billing | The receipt is missing the tax line |
| `syn-receipt-copy` | low | billing | Please email another copy of a correct receipt |
| `syn-invite-steps` | low | how_to | How do I invite a teammate? |
| `syn-icon-pixels` | low | bug | The dark-mode icon sits a little too high |
| `syn-kanban-wish` | low | other | Please add a board view someday |

Every ticket starts with "Synthetic support ticket (practice data, not a real customer)."

The short version of the severity rules:

| Severity | When it fits |
| --- | --- |
| critical | Everyone is blocked, and there is no workaround. |
| high | One person is blocked and has no workaround, or money was taken incorrectly. |
| medium | Something is wrong, and the person can still finish the real task another way. |
| low | A question, a request that does not block anyone, or a cosmetic issue. |

Three more tickets are the few-shot examples. They are not scored. If one of them matches a scored ticket, the script stops with `ExampleLeak` and sends nothing. Showing the model the answer would make the score meaningless.

| Id | Severity | Category | Subject | Scored? |
| --- | --- | --- | --- | --- |
| `ex-blank-search` | high | bug | Search shows a blank page | no |
| `ex-refund-pending` | low | billing | Did the refund leave the account yet? | no |
| `ex-backup-code` | medium | account | Password sign-in fails and the backup code still works | no |

Those three examples do not cover every severity or every category. There is no critical example, no how-to example, and no "other" example. That is part of what the few-shot row is there to show.

### How a reply is scored

Temperature stays at 0, so the pattern is the thing that changes. One call per ticket per pattern is 10 × 5 = 50 calls.

| Score | What "correct" means |
| --- | --- |
| Valid JSON | The reply parses and has the four fields, with an allowed severity and category. |
| Severity | The JSON is valid, and `severity` matches the hand-written label. |
| Category | The JSON is valid, and `category` matches the hand-written label. |
| Tokens, latency, cost | The same measures as Week 2. Cost uses `TOKEN_PRICES_USD_PER_MILLION`. |

An invalid reply is not given a severity or category point. A summary over 25 words is still valid JSON. The 25-word line is an instruction in the constraints prompt. This table does not grade word count.

A full run is 50 short calls. At a few hundred tokens each, that is a few cents. The hard cap is still $0.50. A call that crosses the cap is logged, and the next call is not sent.

`InvalidJsonOutput` and `SchemaMismatch` count as misses and the run keeps going. `ExampleLeak` and `DatasetInvalid` stop the run before any call. `MissingApiKey`, `ModelNotFound`, `ModelCallFailed`, and `BudgetExceeded` stop the run the same way they do in Week 2.

| Failure | When you see it |
| --- | --- |
| `ExampleLeak` | A few-shot example matches a scored ticket. No call is sent. |
| `DatasetInvalid` | A label, an id, or the size of the ticket list is wrong. No call is sent. |

### Run it

From this folder, after `eval $(op signin)`:

```bash
./op-patterns.sh
```

With the key already in the environment:

```bash
export XAI_API_KEY="your-xai-key"
.venv/bin/python patterns_experiment.py
```

The model override is the same as Week 2: `./op-patterns.sh --model grok-4.3`, or set `PROMPT_ARENA_MODEL`. The dollar estimate still uses the default model's prices.

The log is one JSON object per call in `runs/patterns.jsonl`. The comparison is written into the results block below.

### Pattern experiment results

<!-- patterns-experiment-results:start -->

Run `20261129T192150Z` on `grok-4.20-0309-non-reasoning`.

| Pattern | Calls | Valid JSON | Severity | Category | Avg input tokens | Avg output tokens | Avg latency (ms) | Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 10 | 10/10 (100%) | 9/10 (90%) | 8/10 (80%) | 329 | 49 | 1084 | $0.00535 |
| Role | 10 | 10/10 (100%) | 9/10 (90%) | 9/10 (90%) | 346 | 48 | 746 | $0.005543 |
| Few-shot | 10 | 10/10 (100%) | 9/10 (90%) | 10/10 (100%) | 723 | 46 | 707 | $0.010188 |
| Step-by-step | 10 | 10/10 (100%) | 8/10 (80%) | 8/10 (80%) | 384 | 47 | 693 | $0.00597 |
| Constraints | 10 | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) | 595 | 47 | 739 | $0.008613 |

Total: 50 calls, valid JSON 50/50 (100%), severity 45/50 (90%), category 45/50 (90%), estimated cost $0.035662.

Valid JSON means the reply parsed and matched the schema (severity, category, summary, next_step). Severity and category count as correct only when that JSON is valid and the value matches the hand-written label on the ticket. Cost uses `TOKEN_PRICES_USD_PER_MILLION` in `ticket_json.py`.

### What changed

Baseline: JSON 10 of 10, severity 9 of 10, category 8 of 10. Role: JSON 10 of 10, severity 9 of 10, category 9 of 10. Few-shot: JSON 10 of 10, severity 9 of 10, category 10 of 10. Step-by-step: JSON 10 of 10, severity 8 of 10, category 8 of 10. Constraints: JSON 10 of 10, severity 10 of 10, category 10 of 10. Role against baseline: severity 9 to 9, category 8 to 9. Few-shot against baseline: severity 9 to 9, category 8 to 10. Step-by-step against baseline: severity 9 to 8, category 8 to 8. Constraints against baseline: severity 9 to 10, category 8 to 10. Average input tokens per call: Baseline 329, Role 346, Few-shot 723, Step-by-step 384, Constraints 595. Estimated cost for these calls is $0.035662. The cap for the run is $0.50.

<!-- patterns-experiment-results:end -->

## Models and rough prices

| Model | Input per 1M tokens | Output per 1M tokens |
| --- | --- | --- |
| Grok `grok-4.20-0309-non-reasoning` (via the OpenAI-compatible API at `https://api.x.ai/v1`) | $1.25 | $2.50 |
| Gemini `gemini-3.5-flash-lite` | $0.10 | $0.40 |

Cost is estimated as `(input_tokens * input_price + output_tokens * output_price) / 1,000,000`. Prices change, so check each provider's pricing page. The two providers count tokens differently, so compare token numbers loosely.

## When something goes wrong

Failures have names and plain-English messages instead of raw stack traces:

- `MISSING_KEY`: an API key environment variable isn't set.
- `BAD_KEY`: the provider rejected the key.
- `RATE_LIMITED_OR_NO_CREDIT`: too many requests, or no credit left on the account.
- `UNREACHABLE`: the request timed out or couldn't connect.
- `MODEL_ERROR`: the provider returned an error (for example, "high demand").

If one model fails, the other still shows its answer.

## License

Original project code and documentation are licensed under the [MIT License](LICENSE). This license does not relicense third-party incident reports, datasets, or other third-party material. Those materials remain subject to their original rights and terms; existing source links and attributions are retained.

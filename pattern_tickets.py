"""Labeled synthetic support tickets for the prompting-patterns experiment.

Ten tickets are scored. Three other tickets are worked examples for the
few-shot prompt. The examples are not in the scored set. Expected severity
and category were written by hand from SEVERITY_RULES and CATEGORY_RULES.
Those same sentences are what the constraints prompt shows the model.
"""

import re

from ticket_json import (
    CATEGORIES,
    SEVERITIES,
    SchemaMismatch,
    TicketError,
    validate_ticket_schema,
)

SUMMARY_WORD_LIMIT = 25
SCORED_MIN = 8
SCORED_MAX = 12
EXAMPLE_MIN = 2
EXAMPLE_MAX = 3
_ID_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

SEVERITY_RULES = (
    "Severity rules: "
    "critical means every customer, or every person in a company, is blocked from a core task right now and there is no workaround; "
    "high means one person is blocked from a core task and has no workaround, or money was taken incorrectly; "
    "medium means something is wrong, the person can still finish the real task another way, and it is not just cosmetic; "
    "low means a question, a request that does not block anyone, or a cosmetic issue that does not change how the product works."
)

CATEGORY_RULES = (
    "Category rules: "
    "bug means the product does the wrong thing, such as a crash, a blank page, a bad export, or a misdrawn icon; "
    "billing means a charge, a refund, a receipt, or which plan the account is on; "
    "account means sign-in, or a change to the login email or who has access; "
    "how_to means the person asks how to do something and does not describe a failure; "
    "other means a request for something the product does not do, and nothing is broken. "
    "A failed checkout or a broken page is a bug, not billing. "
    "A wrong amount, a refund, a receipt, or a plan change is billing. "
    "If the person cannot sign in, or sign-in fails and another way in still works, use account."
)


class ExampleLeak(TicketError):
    """A few-shot example is the same situation as a ticket being scored."""

    def __init__(self, example_id: str, ticket_id: str, how: str) -> None:
        super().__init__(
            f"few-shot example {example_id} matches scored ticket {ticket_id} ({how}). "
            "That would show the model the answer. No call was sent."
        )


class DatasetInvalid(TicketError):
    """The labeled tickets cannot be scored. Fix them before any call."""

    def __init__(self, detail: str) -> None:
        super().__init__(
            f"the labeled tickets cannot be scored ({detail}). "
            "Fix pattern_tickets.py before running. No call was sent."
        )


class LabeledTicket:
    """One synthetic ticket and the severity and category a reply should match."""

    def __init__(
        self,
        ticket_id: str,
        subject: str,
        details: str,
        expected_severity: str,
        expected_category: str,
        summary: str = "",
        next_step: str = "",
    ) -> None:
        self.ticket_id = ticket_id
        self.subject = subject
        self.details = details
        self.expected_severity = expected_severity
        self.expected_category = expected_category
        self.summary = summary
        self.next_step = next_step

    def render(self) -> str:
        """The text the model sees. It does not include the expected labels."""
        return (
            "Synthetic support ticket (practice data, not a real customer).\n"
            f"Subject: {self.subject}\n"
            f"Details: {self.details}"
        )


# Scored tickets. The comment on each one names the rule clause it uses.
# critical: the whole group is blocked, and there is no workaround.
SCORED_TICKETS = (
    LabeledTicket(
        "syn-checkout-down",
        "Checkout fails for every customer",
        "Since 09:10 UTC, every card payment on the synthetic store returns "
        "processor timeout. No order has completed. There is no other way to pay.",
        "critical",
        "bug",
    ),
    LabeledTicket(
        "syn-sso-lockout",
        "Company sign-in rejects every employee",
        "Since 08:00 UTC, every employee at this synthetic company gets sign-in failed "
        "and cannot open the app. Password reset does not help. The whole team is locked out.",
        "critical",
        "account",
    ),
    # high: one person is blocked with no workaround, or money was taken incorrectly.
    LabeledTicket(
        "syn-double-charge",
        "The card was charged twice for one invoice",
        "Synthetic invoice 8841 was paid once. The card statement shows two charges of $49. "
        "The person wants the extra $49 returned. The app itself still opens.",
        "high",
        "billing",
    ),
    LabeledTicket(
        "syn-settings-crash",
        "The Android app closes on the Settings screen",
        "One synthetic user taps Settings and the app closes. It started after version 4.2.1. "
        "The change they need is inside Settings, and there is no other way to do it.",
        "high",
        "bug",
    ),
    # medium: something is wrong, and there is another way to finish the real task.
    LabeledTicket(
        "syn-export-column",
        "The contact export omits the notes column",
        "One person says the CSV leaves out notes. The notes are still visible on screen, "
        "and they can copy them by hand. Only this export is wrong.",
        "medium",
        "bug",
    ),
    LabeledTicket(
        "syn-tax-line",
        "The receipt is missing the tax line",
        "The synthetic receipt for a $49 charge shows the correct total, and the card was "
        "charged that amount once. The tax line is blank. The person can keep using the "
        "product and can file the charge with a note, but the receipt itself is wrong.",
        "medium",
        "billing",
    ),
    # low: a question, a non-blocking request, or a cosmetic issue.
    LabeledTicket(
        "syn-receipt-copy",
        "Please email another copy of a correct receipt",
        "Last month's $49 charge was correct. The person wants the receipt emailed again. "
        "They can use the product. Nothing failed.",
        "low",
        "billing",
    ),
    LabeledTicket(
        "syn-invite-steps",
        "How do I invite a teammate?",
        "The person asks where to click to invite a teammate. They have not tried yet. "
        "They do not say anything is broken.",
        "low",
        "how_to",
    ),
    LabeledTicket(
        "syn-icon-pixels",
        "The dark-mode icon sits a little too high",
        "On the settings screen the moon icon is about 2 pixels too high. The toggle still "
        "works. Nothing about how the product works has changed.",
        "low",
        "bug",
    ),
    LabeledTicket(
        "syn-kanban-wish",
        "Please add a board view someday",
        "The person likes the list and wants a board view in the future. Nothing is broken. "
        "They are not asking how to do a task the product already does.",
        "low",
        "other",
    ),
)

# Held out of the scored set. The few-shot prompt shows these, then a new ticket.
EXAMPLES = (
    LabeledTicket(
        "ex-blank-search",
        "Search shows a blank page",
        "One shopper types a query on the synthetic shop and the page goes blank. "
        "Category links also fail to list products. They cannot find a product.",
        "high",
        "bug",
        summary="Search and category pages go blank, so products cannot be found.",
        next_step="Reproduce the blank page with a one-word search.",
    ),
    LabeledTicket(
        "ex-refund-pending",
        "Did the refund leave the account yet?",
        "A $12 refund shows as pending from yesterday. The person asks if it was sent. "
        "They can still shop. The original charge was correct.",
        "low",
        "billing",
        summary="The person asks whether a pending $12 refund was sent.",
        next_step="Look up the refund and reply with the expected date.",
    ),
    LabeledTicket(
        "ex-backup-code",
        "Password sign-in fails and the backup code still works",
        "One person types the right password and the synthetic app says try again. "
        "They can still get in with a backup code and keep working. Nothing else is failing.",
        "medium",
        "account",
        summary="Password sign-in fails, and a backup code still works.",
        next_step="Confirm the backup code works, then reset the password.",
    ),
)


def normalize(text: str) -> str:
    """Lowercase, drop punctuation, and collapse spaces, for leak comparisons."""
    letters = [ch if ch.isalnum() else " " for ch in text.casefold()]
    return " ".join("".join(letters).split())


def example_answer(example: LabeledTicket) -> dict:
    """The JSON the few-shot prompt shows for one worked example."""
    try:
        return validate_ticket_schema(
            {
                "severity": example.expected_severity,
                "category": example.expected_category,
                "summary": example.summary,
                "next_step": example.next_step,
            }
        )
    except SchemaMismatch as exc:
        raise DatasetInvalid(f"example {example.ticket_id} has a bad answer ({exc})") from None


def find_leak(
    examples: tuple[LabeledTicket, ...],
    scored: tuple[LabeledTicket, ...],
) -> tuple[LabeledTicket, LabeledTicket, str] | None:
    """Return (example, scored ticket, how) when an example would give away an answer."""
    for example in examples:
        example_subject = normalize(example.subject)
        example_details = normalize(example.details)
        example_text = normalize(example.render())
        for ticket in scored:
            ticket_subject = normalize(ticket.subject)
            ticket_details = normalize(ticket.details)
            ticket_text = normalize(ticket.render())
            if example.ticket_id == ticket.ticket_id:
                return example, ticket, "same id"
            if example_subject == ticket_subject:
                return example, ticket, "same subject"
            if example_details and example_details == ticket_details:
                return example, ticket, "same details"
            if example_text == ticket_text:
                return example, ticket, "same ticket text"
            if _phrase_inside(example_subject, f"{ticket_subject} {ticket_details}"):
                return example, ticket, "the example subject appears in the scored ticket"
            if _phrase_inside(ticket_subject, f"{example_subject} {example_details}"):
                return example, ticket, "the scored subject appears in the example"
    return None


def _phrase_inside(phrase: str, haystack: str) -> bool:
    if len(phrase.split()) < 4:
        return False
    return phrase in haystack


def _check_ticket(ticket: LabeledTicket, *, example: bool) -> None:
    if not _ID_RE.fullmatch(ticket.ticket_id):
        raise DatasetInvalid(f"{ticket.ticket_id!r} is not a lowercase id")
    if not ticket.subject.strip() or not ticket.details.strip():
        raise DatasetInvalid(f"{ticket.ticket_id} needs a subject and details")
    if ticket.expected_severity not in SEVERITIES:
        raise DatasetInvalid(
            f"{ticket.ticket_id} severity must be one of {', '.join(SEVERITIES)} "
            f"(got {ticket.expected_severity!r})"
        )
    if ticket.expected_category not in CATEGORIES:
        raise DatasetInvalid(
            f"{ticket.ticket_id} category must be one of {', '.join(CATEGORIES)} "
            f"(got {ticket.expected_category!r})"
        )
    rendered = ticket.render()
    if "synthetic" not in rendered.casefold() or "not a real customer" not in rendered.casefold():
        raise DatasetInvalid(f"{ticket.ticket_id} is not marked as synthetic practice data")
    if example:
        example_answer(ticket)
        return
    if ticket.summary.strip() or ticket.next_step.strip():
        raise DatasetInvalid(
            f"scored ticket {ticket.ticket_id} includes a written answer. "
            "Answers belong only on few-shot examples."
        )


def _require_unique(tickets: tuple[LabeledTicket, ...], field: str, what: str) -> None:
    seen: dict[str, str] = {}
    for ticket in tickets:
        raw = ticket.ticket_id if field == "ticket_id" else getattr(ticket, field)
        key = raw if field == "ticket_id" else normalize(raw)
        if key in seen:
            raise DatasetInvalid(
                f"two tickets share {what}: {seen[key]} and {ticket.ticket_id}"
            )
        seen[key] = ticket.ticket_id


def check_dataset(
    scored: tuple[LabeledTicket, ...] = SCORED_TICKETS,
    examples: tuple[LabeledTicket, ...] = EXAMPLES,
    *,
    enforce_size: bool = True,
) -> None:
    """Raise DatasetInvalid or ExampleLeak before any model call.

    A leak is raised as ExampleLeak, not DatasetInvalid, so the message names
    the example that would give the answer away. Size is checked after that,
    and only when enforce_size is true. A one-ticket test can turn it off.
    The shipped lists are 10 scored tickets and 3 examples, inside the bounds.
    """
    for ticket in scored:
        _check_ticket(ticket, example=False)
    for example in examples:
        _check_ticket(example, example=True)
    leak = find_leak(tuple(examples), tuple(scored))
    if leak is not None:
        example, ticket, how = leak
        raise ExampleLeak(example.ticket_id, ticket.ticket_id, how)
    combined = tuple(scored) + tuple(examples)
    _require_unique(combined, "ticket_id", "an id")
    _require_unique(scored, "subject", "a subject")
    _require_unique(scored, "details", "details")
    if not enforce_size:
        return
    if not SCORED_MIN <= len(scored) <= SCORED_MAX:
        raise DatasetInvalid(
            f"need {SCORED_MIN} to {SCORED_MAX} scored tickets (got {len(scored)})"
        )
    if not EXAMPLE_MIN <= len(examples) <= EXAMPLE_MAX:
        raise DatasetInvalid(
            f"need {EXAMPLE_MIN} or {EXAMPLE_MAX} few-shot examples (got {len(examples)})"
        )

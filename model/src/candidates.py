import pandas as pd
from tqdm import tqdm

from src.config import (
    MONEY_RE,
    COMPOUND_MILLION_RE,
    WORD_RE,
)
from src.preprocessing import clean_text, messages_from


REGEXES = (MONEY_RE, COMPOUND_MILLION_RE, WORD_RE)

CANDIDATE_COLUMNS = [
    "chat_id",
    "vertical",
    "candidate",
    "context",
]


def find_spans(text):
    text = clean_text(text)
    spans = []

    for regex in REGEXES:
        for match in regex.finditer(text):
            candidate = match.group().strip()

            if candidate:
                spans.append((match.start(), match.end(), candidate))

    spans = sorted(
        set(spans),
        key=lambda span: (span[0], -(span[1] - span[0])),
    )

    result = []

    for start, end, candidate in spans:
        is_nested = any(
            start >= old_start and end <= old_end
            for old_start, old_end, _ in result
        )

        if not is_nested:
            result.append((start, end, candidate))

    return sorted(result, key=lambda span: (span[0], span[1]))


def make_context(messages, idx):
    parts = []

    start = max(0, idx - 2)
    end = min(len(messages), idx + 2)

    for j in range(start, end):
        message = messages[j]

        role = "BUYER" if message.get("side") is False else "SELLER"
        marker = " [CURRENT]" if j == idx else ""
        message_text = clean_text(message.get("text", ""))

        parts.append(f"{role}{marker}: {message_text}")

    return " [SEP] ".join(parts)


def build_candidates(frame):
    rows = []

    for row in tqdm(
        frame.itertuples(index=False),
        total=len(frame),
        desc="Кандидаты",
    ):
        messages = messages_from(row.payload)

        for index, message in enumerate(messages):
            if message.get("side") is not False:
                continue

            message_text = message.get("text", "")
            context = make_context(messages, index)

            for _, _, candidate in find_spans(message_text):
                rows.append({
                    "chat_id": str(row.chat_id),
                    "vertical": row.vertical,
                    "candidate": candidate,
                    "context": context,
                })

    return pd.DataFrame(rows, columns=CANDIDATE_COLUMNS)

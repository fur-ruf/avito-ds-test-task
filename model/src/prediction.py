import re

from src.config import NUM, UNIT, WORD_AMOUNTS


RANGE_RE = re.compile(
    rf"({NUM})\s*[-–—]\s*({NUM})\s*({UNIT})?",
    re.IGNORECASE,
)

NUMBER_RE = re.compile(NUM, re.IGNORECASE)

COMPOUND_RE = re.compile(
    rf"{NUM}\s*(?:млн|мил(?:лион(?:а|ов)?)?|лям(?:а|ов)?)\s+(\d{{1,3}})"
)

MILLION_RE = re.compile(r"(млн|мил|лям)")

THOUSAND_SUFFIX_RE = re.compile(
    r"\s*(тыс|тыщ|т\s*\.?\s*р|тр|т|к|k)"
)

MILLION_SUFFIX_RE = re.compile(
    r"\s*(млн|мл|мил|лям)"
)


def _clean_number_token(token):
    token = (
        token.strip()
        .replace("\u00a0", " ")
        .replace("’", "'")
        .replace("'", "")
    )

    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", token):
        return float(re.sub(r"[.,]", "", token))

    if re.fullmatch(r"\d{1,3}(?:\s\d{3})+", token):
        return float(re.sub(r"\s", "", token))

    return float(token.replace(",", "."))


def _word_amount(text):
    for word, number in WORD_AMOUNTS.items():
        if re.search(rf"\b{word}\b", text):
            return float(number)

    return None


def amount(text):
    value = (
        str(text)
        .lower()
        .strip()
        .replace("\u00a0", " ")
        .replace("’", "'")
    )

    range_match = RANGE_RE.search(value)

    if range_match:
        number_token = range_match.group(2)
        suffix = (range_match.group(3) or "").strip()
    else:
        number_match = NUMBER_RE.search(value)

        if not number_match:
            return _word_amount(value)

        number_token = number_match.group()
        suffix = value[number_match.end():].strip()

    try:
        number = _clean_number_token(number_token)
    except ValueError:
        return None

    if MILLION_RE.search(value):
        if range_match is None:
            compound = COMPOUND_RE.search(value)

            if compound:
                tail = float(compound.group(1))
                return number * 1_000_000 + tail * 1_000

        return number * 1_000_000

    if THOUSAND_SUFFIX_RE.match(suffix):
        return number * 1_000

    if MILLION_SUFFIX_RE.match(suffix):
        return number * 1_000_000

    return number


def predict(frame, candidates, thresholds):
    predictions = {
        str(chat_id): "NONE"
        for chat_id in frame.chat_id
    }

    if candidates.empty:
        return predictions

    for chat_id, group in candidates.groupby("chat_id"):
        vertical = group.vertical.iloc[0]
        threshold = thresholds.get(vertical, 0.5)

        accepted = group.loc[group.prob >= threshold].copy()

        if accepted.empty:
            continue

        accepted["numeric"] = accepted.candidate.map(amount)
        accepted = accepted.dropna(subset=["numeric"])

        if accepted.empty:
            continue

        accepted = accepted.sort_values(
            ["numeric", "prob"],
            ascending=[False, False],
        )

        predictions[str(chat_id)] = str(accepted.iloc[0].candidate).strip()

    return predictions

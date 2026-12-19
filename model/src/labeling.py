import re
import pandas as pd


def norm(text):
    text = str(text).strip().lower()
    text = text.replace("\u00a0", " ").replace("’", "'")
    text = re.sub(r"\s+", " ", text)

    return text.strip(" .,!?;:")


def add_labels(candidates, source):
    result = candidates.copy()

    if result.empty:
        result["label"] = pd.Series(dtype=int)
        return result

    targets = dict(
        zip(
            source.chat_id.astype(str),
            source.target.astype(str),
        )
    )

    labels = []

    for chat_id, candidate in zip(
        result.chat_id,
        result.candidate,
    ):
        target = targets.get(str(chat_id), "NONE")

        label = (
            target.upper() != "NONE"
            and norm(candidate) == norm(target)
        )

        labels.append(int(label))

    result["label"] = labels

    return result


def coverage(source, candidates):
    positive_ids = set(
        source.loc[
            source.target.astype(str).str.upper() != "NONE",
            "chat_id",
        ].astype(str)
    )

    found_ids = set(
        candidates.loc[
            candidates.label == 1,
            "chat_id",
        ].astype(str)
    )

    if not positive_ids:
        return 0.0

    return len(positive_ids & found_ids) / len(positive_ids)

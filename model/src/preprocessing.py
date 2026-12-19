import json
import pandas as pd

from src.config import DATA_DIR, PLACEHOLDER_RE


REQUIRED_COLUMNS = {"chat_id", "vertical", "payload"}
DATASETS = ("train", "val", "test")


def clean_text(text):
    text = "" if text is None else str(text)
    return PLACEHOLDER_RE.sub(" ", text)


def messages_from(payload):
    try:
        messages = (
            json.loads(payload)
            if isinstance(payload, str)
            else payload
        )
    except (json.JSONDecodeError, TypeError):
        return []

    return messages if isinstance(messages, list) else []


def read_data():
    paths = {
        name: DATA_DIR / f"{name}.csv"
        for name in DATASETS
    }

    missing = [
        str(path)
        for path in paths.values()
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Не найдены файлы:\n"
            + "\n".join(missing)
            + "\nПоложить CSV в data/"
        )

    datasets = {
        name: pd.read_csv(
            path,
            dtype={"chat_id": str},
            encoding="utf-8",
        )
        for name, path in paths.items()
    }

    for name, frame in datasets.items():
        if not REQUIRED_COLUMNS.issubset(frame.columns):
            raise ValueError(
                f"{name}: нужны колонки {REQUIRED_COLUMNS}"
            )

    return datasets["train"], datasets["val"], datasets["test"]

import re
from pathlib import Path

PROJECT_ROOT = Path(".")

DEVICE = "mps"
PRICE_BATCH_SIZE = 32

DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = PROJECT_ROOT / "models" / "price_classifier"

MODEL_NAME = "cointegrated/rubert-tiny2"

EPOCHS = 4
MAX_LEN = 384
LR = 3e-5

SEED = 42

VERTICALS = ["Goods", "Transport", "Realty", "Services"]

NUM = (
    r"(?:"
    r"\d{1,3}(?:[ \u00a0.,'’]\d{3})+(?:[.,]\d+)?"
    r"|"
    r"\d+(?:[.,]\d+)?"
    r")"
)

UNIT = (
    r"(?:"
    r"тыс(?:яч(?:и|а)?)?\.?"
    r"|тыщ"
    r"|т\s*\.?\s*р\.?"
    r"|тр\.?"
    r"|т"
    r"|к|k"
    r"|млн\.?"
    r"|мл"
    r"|мил(?:лион(?:а|ов)?)?"
    r"|лям(?:а|ов)?"
    r"|руб(?:лей|ля|\.?)?"
    r"|₽|р\.?"
    r")"
)

COMPOUND_MILLION_RE = re.compile(
    rf"(?<![\w]){NUM}\s*(?:млн|мил(?:лион(?:а|ов)?)?|лям(?:а|ов)?)"
    rf"\s+\d{{1,3}}(?![\w])",
    re.IGNORECASE,
)

MONEY_RE = re.compile(
    rf"(?<![\w])(?:"
    rf"{NUM}\s*(?:{UNIT})?"
    rf"|"
    rf"{NUM}\s*[-–—]\s*{NUM}\s*(?:{UNIT})?"
    rf")(?![\w])",
    re.IGNORECASE,
)

WORD_RE = re.compile(
    r"\b(?:"
    r"полтора|полторы|пара|"
    r"сто|двести|триста|четыреста|пятьсот|"
    r"шестьсот|семьсот|восемьсот|девятьсот|"
    r"тысяча|тысячи|тысяч|миллион|миллиона|миллионов"
    r")\b",
    re.IGNORECASE,
)

PLACEHOLDER_RE = re.compile(
    r"<[A-ZА-Я0-9_ -]*#\d+[^>]*>",
    re.IGNORECASE,
)

WORD_AMOUNTS = {
    "пара": 2,
    "полтора": 1.5,
    "полторы": 1.5,
    "сто": 100,
    "двести": 200,
    "триста": 300,
    "четыреста": 400,
    "пятьсот": 500,
    "шестьсот": 600,
    "семьсот": 700,
    "восемьсот": 800,
    "девятьсот": 900,
    "тысяча": 1000,
    "тысячи": 1000,
    "тысяч": 1000,
    "миллион": 1_000_000,
    "миллиона": 1_000_000,
    "миллионов": 1_000_000,
}

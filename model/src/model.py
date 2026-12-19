from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)
from transformers.utils import logging

from src.config import MODEL_NAME


logging.set_verbosity_error()


def create_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
    )

    return model, tokenizer
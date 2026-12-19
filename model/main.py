import random
import json
import numpy as np
import pandas as pd
import torch

from src.config import (
    OUTPUT_DIR,
    MODEL_DIR,
    SEED,
    DEVICE,
    PRICE_BATCH_SIZE
)
from src.candidates import build_candidates
from src.labeling import add_labels, coverage
from src.training import train_model, get_probs
from src.prediction import predict
from src.evaluation import tune_thresholds, evaluate
from src.preprocessing import read_data


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device(DEVICE)
    batch_size = PRICE_BATCH_SIZE

    train, val, test = read_data()

    print(
        "Shapes:",
        train.shape,
        val.shape,
        test.shape,
    )

    train_candidates = add_labels(
        build_candidates(train),
        train,
    )

    val_candidates = add_labels(
        build_candidates(val),
        val,
    )

    test_candidates = build_candidates(test)

    print(
        "Candidates train/val/test:",
        len(train_candidates),
        len(val_candidates),
        len(test_candidates),
    )

    print(
        f"Candidate coverage "
        f"train={coverage(train, train_candidates):.4f}, "
        f"val={coverage(val, val_candidates):.4f}"
    )

    if train_candidates.empty or train_candidates.label.sum() == 0:
        raise RuntimeError("Нет положительных кандидатов.")

    model, tokenizer = train_model(
        train_candidates,
        val_candidates,
        device,
        batch_size,
    )

    val_candidates = val_candidates.copy()

    val_candidates["prob"] = get_probs(
        model,
        tokenizer,
        val_candidates,
        device,
        batch_size,
    )

    thresholds = tune_thresholds(val, val_candidates)

    val_predictions = predict(val, val_candidates, thresholds)

    scores, macro_f1 = evaluate(val, val_predictions)

    print(
        "\nValidation results:\n",
        scores.to_string(index=False),
        f"\nMacro-F1: {macro_f1:.5f}",
    )

    test_candidates["prob"] = get_probs(
        model,
        tokenizer,
        test_candidates,
        device,
        batch_size,
    )

    test_predictions = predict(
        test,
        test_candidates,
        thresholds,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    answer = pd.DataFrame({
        "chat_id": test.chat_id.astype(str),
        "target_price": (
            test.chat_id.astype(str)
            .map(test_predictions)
            .fillna("NONE")
        ),
    })

    answer["target_price"] = answer.target_price.replace("", "NONE")

    answer.to_csv(OUTPUT_DIR / "answer.csv", index=False, encoding="utf-8")

    with open(OUTPUT_DIR / "thresholds.json", "w", encoding="utf-8") as file:
        json.dump(thresholds, file, ensure_ascii=False, indent=2)

    print("\nSaved:")
    print("-", OUTPUT_DIR / "answer.csv")
    print("-", OUTPUT_DIR / "thresholds.json")
    print("-", MODEL_DIR)

    print("\nTest answer preview:")
    print(answer.head(10).to_string(index=False))


if __name__ == "__main__":
    main()

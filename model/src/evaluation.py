import numpy as np
import pandas as pd

from src.config import VERTICALS
from src.prediction import predict


def f1_vertical(frame, predictions, vertical):
    subset = frame[frame.vertical == vertical]

    predicted_count = 0
    actual_count = 0
    correct_count = 0

    for row in subset.itertuples():
        gold = str(row.target)
        guess = predictions.get(str(row.chat_id), "NONE")

        predicted_count += guess.upper() != "NONE"
        actual_count += gold.upper() != "NONE"
        correct_count += guess == gold and gold.upper() != "NONE"

    denominator = predicted_count + actual_count

    score = 2 * correct_count / denominator if denominator else 0

    return score, predicted_count, actual_count, correct_count


def tune_thresholds(val, candidates):
    thresholds = {}

    for vertical in VERTICALS:
        vertical_val = val[val.vertical == vertical]
        vertical_candidates = candidates[
            candidates.vertical == vertical
        ]

        best_score = -1
        best_threshold = 0.5

        for threshold in np.arange(0.10, 0.91, 0.05):
            predictions = predict(
                vertical_val,
                vertical_candidates,
                {vertical: float(threshold)},
            )

            score, *_ = f1_vertical(
                vertical_val,
                predictions,
                vertical,
            )

            if score > best_score:
                best_score = score
                best_threshold = float(threshold)

        thresholds[vertical] = best_threshold

        print(
            f"{vertical}: "
            f"threshold={best_threshold:.2f}, "
            f"F1={best_score:.5f}"
        )

    return thresholds


def evaluate(frame, predictions):
    rows = []

    for vertical in VERTICALS:
        score, predicted, actual, correct = f1_vertical(
            frame,
            predictions,
            vertical,
        )

        rows.append({
            "vertical": vertical,
            "P": predicted,
            "T": actual,
            "C": correct,
            "F1": score,
        })

    scores = pd.DataFrame(rows)

    return scores, scores.F1.mean()


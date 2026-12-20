import json
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import src.dataset as dataset_module
from src.candidates import build_candidates
from src.config import OUTPUT_DIR, SEED
from src.dataset import CandDataset, collate
from src.evaluation import evaluate, tune_thresholds
from src.labeling import add_labels, coverage
from src.model import create_model
from src.prediction import predict
from src.preprocessing import read_data


DEV_FRACTION = 0.15
RESULTS_DIR = OUTPUT_DIR / "hyperparameter_search"

EXPERIMENTS = [
    {"name": "lr3e-5_ep4_len384_bs16", "learning_rate": 3e-5, "epochs": 4, "max_length": 384, "batch_size": 16, "weight_decay": 0.01},
    {"name": "lr2e-5_ep4_len384_bs32", "learning_rate": 2e-5, "epochs": 4, "max_length": 384, "batch_size": 32, "weight_decay": 0.01},
    {"name": "lr3e-5_ep3_len384_bs32", "learning_rate": 3e-5, "epochs": 3, "max_length": 384, "batch_size": 32, "weight_decay": 0.01},
    {"name": "lr3e-5_ep5_len384_bs32", "learning_rate": 3e-5, "epochs": 5, "max_length": 384, "batch_size": 32, "weight_decay": 0.01},
    {"name": "lr3e-5_ep4_len512_bs32", "learning_rate": 3e-5, "epochs": 4, "max_length": 512, "batch_size": 32, "weight_decay": 0.01},
    {"name": "lr4e-5_ep4_len384_bs32", "learning_rate": 4e-5, "epochs": 4, "max_length": 384, "batch_size": 32, "weight_decay": 0.01},
]


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def split_data(data):
    meta = data[["chat_id", "vertical", "target"]].copy()
    meta["has_target"] = meta["target"].astype(str).str.upper() != "NONE"
    rng = np.random.default_rng(SEED)
    dev_ids = []

    for _, group in meta.groupby(["vertical", "has_target"], dropna=False):
        ids = group["chat_id"].astype(str).drop_duplicates().to_numpy()
        rng.shuffle(ids)
        if len(ids) > 1:
            count = min(max(1, round(len(ids) * DEV_FRACTION)), len(ids) - 1)
            dev_ids.extend(ids[:count])

    dev_ids = set(dev_ids)
    chat_ids = data["chat_id"].astype(str)
    fit = data.loc[~chat_ids.isin(dev_ids)].reset_index(drop=True)
    dev = data.loc[chat_ids.isin(dev_ids)].reset_index(drop=True)
    return fit, dev


def make_loader(data, tokenizer, batch_size, with_labels, shuffle=False):
    dataset = CandDataset(data, tokenizer, with_labels=with_labels)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: collate(batch, tokenizer),
    )


@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    labels = []
    probabilities = []

    for batch in loader:
        if "labels" in batch:
            labels.extend(batch["labels"].cpu().numpy())
        inputs = {key: value.to(device) for key, value in batch.items() if key != "labels"}
        logits = model(**inputs).logits
        probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())

    return np.asarray(labels, dtype=int), np.asarray(probabilities, dtype=float)


def candidate_f1(labels, probabilities):
    predicted = probabilities >= 0.5
    tp = np.sum(predicted & (labels == 1))
    fp = np.sum(predicted & (labels == 0))
    fn = np.sum(~predicted & (labels == 1))
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0


def train(values, fit_candidates, dev_candidates, device):
    dataset_module.MAX_LEN = values["max_length"]
    model, tokenizer = create_model()
    model.to(device)

    fit_loader = make_loader(fit_candidates, tokenizer, values["batch_size"], True, True)
    dev_loader = make_loader(dev_candidates, tokenizer, max(8, values["batch_size"]), True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=values["learning_rate"],
        weight_decay=values["weight_decay"],
    )

    best_f1 = -1
    best_epoch = 0
    best_state = None
    logs = []

    for epoch in range(values["epochs"]):
        model.train()
        losses = []

        for batch in tqdm(fit_loader, desc=f"Epoch {epoch + 1}/{values['epochs']}", leave=False):
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        labels, probabilities = get_predictions(model, dev_loader, device)
        score = candidate_f1(labels, probabilities)
        mean_loss = float(np.mean(losses))
        logs.append({"epoch": epoch + 1, "train_loss": mean_loss, "candidate_f1": score})
        print(f"Epoch {epoch + 1}: loss={mean_loss:.5f}, candidate F1={score:.5f}")

        if score > best_f1:
            best_f1 = score
            best_epoch = epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, tokenizer, best_f1, best_epoch, logs


def score_candidates(model, tokenizer, candidates, device, batch_size):
    loader = make_loader(candidates, tokenizer, max(8, batch_size), False)
    return get_predictions(model, loader, device)[1]


def run_experiment(values, fit_candidates, dev_candidates, dev_data, val_data, val_candidates, device):
    print(f"\n{'=' * 60}\n{values['name']}\n{values}")
    set_seed()

    model, tokenizer, candidate_score, best_epoch, logs = train(
        values, fit_candidates, dev_candidates, device
    )

    dev_scored = dev_candidates.copy()
    dev_scored["prob"] = score_candidates(
        model, tokenizer, dev_candidates, device, values["batch_size"]
    )
    thresholds = tune_thresholds(dev_data, dev_scored)

    val_scored = val_candidates.copy()
    val_scored["prob"] = score_candidates(
        model, tokenizer, val_candidates, device, values["batch_size"]
    )
    predictions = predict(val_data, val_scored, thresholds)
    scores, macro_f1 = evaluate(val_data, predictions)

    result = {
        **values,
        "internal_candidate_f1": candidate_score,
        "best_epoch": best_epoch,
        "macro_f1": float(macro_f1),
        "goods_f1": float(scores.loc[scores.vertical == "Goods", "F1"].iloc[0]),
        "transport_f1": float(scores.loc[scores.vertical == "Transport", "F1"].iloc[0]),
        "realty_f1": float(scores.loc[scores.vertical == "Realty", "F1"].iloc[0]),
        "services_f1": float(scores.loc[scores.vertical == "Services", "F1"].iloc[0]),
        "thresholds": json.dumps(thresholds, ensure_ascii=False),
    }

    print(scores.to_string(index=False))
    print(f"Macro-F1: {macro_f1:.5f}")

    return result, logs


def main():
    set_seed()
    device = get_device()
    print(f"Device: {device}")
    print(f"Seed: {SEED}")

    train_data, val_data, _ = read_data()
    fit_data, dev_data = split_data(train_data)

    fit_candidates = add_labels(build_candidates(fit_data), fit_data)
    dev_candidates = add_labels(build_candidates(dev_data), dev_data)
    val_candidates = add_labels(build_candidates(val_data), val_data)

    print(f"Dialogues: fit={len(fit_data)}, internal_dev={len(dev_data)}, validation={len(val_data)}")
    print(
        f"Coverage: fit={coverage(fit_data, fit_candidates):.4f}, "
        f"internal_dev={coverage(dev_data, dev_candidates):.4f}, "
        f"validation={coverage(val_data, val_candidates):.4f}"
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    all_logs = {}

    for values in EXPERIMENTS:
        result, logs = run_experiment(
            values, fit_candidates, dev_candidates, dev_data,
            val_data, val_candidates, device
        )
        results.append(result)
        all_logs[values["name"]] = logs

        pd.DataFrame(results).sort_values("macro_f1", ascending=False).to_csv(
            RESULTS_DIR / "results.csv", index=False, encoding="utf-8-sig"
        )
        with open(RESULTS_DIR / "training_logs.json", "w", encoding="utf-8") as file:
            json.dump(all_logs, file, ensure_ascii=False, indent=2)

    ranking = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
    columns = ["name", "macro_f1", "goods_f1", "transport_f1", "realty_f1", "services_f1", "best_epoch"]
    print("\nFinal ranking:")
    print(ranking[columns].to_string(index=False))
    print(f"\nResults saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()

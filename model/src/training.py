import numpy as np
import torch

from tqdm import tqdm
from torch.utils.data import DataLoader

from src.dataset import CandDataset, collate
from src.model import create_model
from src.config import EPOCHS, LR


def binary_metrics(targets, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)

    true_positive = np.sum((predictions == 1) & (targets == 1))
    false_positive = np.sum((predictions == 1) & (targets == 0))
    false_negative = np.sum((predictions == 0) & (targets == 1))

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return precision, recall, f1


@torch.no_grad()
def infer(model, loader, device, labels=False):
    model.eval()

    probabilities = []
    targets = []

    for batch in loader:
        if labels:
            targets.extend(batch["labels"].numpy().tolist())

        batch = {
            key: value.to(device)
            for key, value in batch.items()
            if key != "labels"
        }

        logits = model(**batch).logits

        probabilities.extend(
            torch.softmax(logits, dim=-1)[:, 1]
            .cpu()
            .numpy()
            .tolist()
        )

    return np.asarray(targets, dtype=int), np.asarray(probabilities)


def train_model(train_candidates, val_candidates, device, batch_size):
    model, tokenizer = create_model()
    model = model.to(device)

    train_dataset = CandDataset(train_candidates, tokenizer,True)

    val_dataset = CandDataset(val_candidates, tokenizer,True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, tokenizer),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=max(8, batch_size),
        shuffle=False,
        collate_fn=lambda batch: collate(batch, tokenizer),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    best_f1 = -1
    best_state = None

    for epoch in range(EPOCHS):
        model.train()
        losses = []

        for batch in tqdm(
                train_loader,
                desc=f"Epoch {epoch + 1}/{EPOCHS}",
        ):
            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            optimizer.zero_grad(set_to_none=True)

            loss = model(**batch).loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)

            optimizer.step()
            losses.append(loss.item())

        targets, probabilities = infer(model, val_loader, device, labels=True)

        precision, recall, f1 = binary_metrics(targets, probabilities)

        print(
            f"Epoch {epoch + 1}: "
            f"train_loss={np.mean(losses):.5f}, "
            f"candidate_F1={f1:.5f}, "
            f"precision={precision:.5f}, "
            f"recall={recall:.5f}"
        )

        if f1 > best_f1:
            best_f1 = f1

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is not None:
        model.load_state_dict(best_state)

    print(f"\nBest candidate F1: {best_f1:.5f}")

    return model, tokenizer


def get_probs(model, tokenizer, frame, device, batch_size):
    if frame.empty:
        return np.array([])

    dataset = CandDataset(frame, tokenizer,False)

    loader = DataLoader(
        dataset,
        batch_size=max(8, batch_size),
        shuffle=False,
        collate_fn=lambda batch: collate(batch, tokenizer),
    )

    return infer(model, loader, device)[1]

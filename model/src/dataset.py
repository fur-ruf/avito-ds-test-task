import torch
from torch.utils.data import Dataset

from src.config import MAX_LEN


class CandDataset(Dataset):
    def __init__(self, frame, tokenizer, with_labels):
        self.frame = frame
        self.tokenizer = tokenizer
        self.with_labels = with_labels

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]

        text = f"{row.context} [CANDIDATE_PRICE] {row.candidate}"

        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=MAX_LEN,
        )

        item = {
            key: torch.tensor(value, dtype=torch.long)
            for key, value in encoded.items()
        }

        if self.with_labels:
            item["labels"] = torch.tensor(
                int(row.label),
                dtype=torch.long,
            )

        return item


def collate(batch, tokenizer):
    labels = None

    if "labels" in batch[0]:
        labels = torch.stack([
            item.pop("labels")
            for item in batch
        ])

    result = tokenizer.pad(
        batch,
        padding=True,
        return_tensors="pt",
    )

    if labels is not None:
        result["labels"] = labels

    return result

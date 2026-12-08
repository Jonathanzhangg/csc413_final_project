"""Load saved token IDs and classify Steam reviews with a packed LSTM."""

import csv
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence, pad_sequence

from experiments.data.tokenizer import MAX_TOKENS, PAD_ID


def load_reviews(path: Path, vocabulary_size: int) -> list[tuple[Tensor, int]]:
    reviews = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"token_ids", "length", "label"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} must contain token_ids, length, and label columns")
        for row in reader:
            try:
                tokens = json.loads(row["token_ids"])
                length = int(row["length"])
                label = int(row["label"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}, line {reader.line_num}: invalid encoded review") from error
            if (
                not isinstance(tokens, list)
                or not 1 <= length <= MAX_TOKENS
                or len(tokens) != length
                or any(type(token) is not int or not PAD_ID < token < vocabulary_size for token in tokens)
                or label not in (0, 1)
            ):
                raise ValueError(f"{path}, line {reader.line_num}: invalid tokens, length, or label")
            reviews.append((torch.tensor(tokens, dtype=torch.long), label))
    if not reviews:
        raise ValueError(f"{path} contains no reviews")
    return reviews


def collate_reviews(batch: list[tuple[Tensor, int]]) -> tuple[Tensor, Tensor, Tensor]:
    tokens, labels = zip(*batch)
    padded = pad_sequence(tokens, batch_first=True, padding_value=PAD_ID)
    lengths = torch.tensor([sequence.numel() for sequence in tokens], dtype=torch.long)
    targets = torch.tensor(labels, dtype=torch.float32)
    return padded, lengths, targets


class ReviewLSTM(nn.Module):
    def __init__(self, vocabulary_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 128, padding_idx=PAD_ID)
        self.encoder = nn.LSTM(128, 128, batch_first=True)
        self.dropout = nn.Dropout(p=0.3)
        self.classifier = nn.Linear(128, 1)

    def forward(self, tokens: Tensor, lengths: Tensor) -> Tensor:
        packed = pack_padded_sequence(tokens, lengths, batch_first=True, enforce_sorted=False)
        # Embed only actual tokens and keep the ordering metadata for the LSTM.
        embedded = PackedSequence(
            self.embedding(packed.data), packed.batch_sizes, packed.sorted_indices, packed.unsorted_indices
        )
        _, (hidden, _) = self.encoder(embedded)
        return self.classifier(self.dropout(hidden[-1])).squeeze(-1)

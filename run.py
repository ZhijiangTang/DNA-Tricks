"""Compare neighbor masking, complementary strand prediction and token removal."""
import csv
from copy import deepcopy
from pathlib import Path
from datetime import datetime

import torch
from torch import nn
from torch.nn.functional import cross_entropy

from dataset.data import batches
from guide.csp import targets
from guide.masking import mask
from tokenizer.kmer import PAIRS, PAD, MASK, remove


class SequenceEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(PAD + 1, 32)
        self.position = nn.Parameter(torch.randn(16, 32) * 0.02)
        self.encoder = nn.TransformerEncoderLayer(32, 4, 64, dropout=0, batch_first=True)
        self.main = nn.Linear(32, len(PAIRS))
        self.aux = nn.Linear(32, len(PAIRS))

    def forward(self, x):
        h = self.encoder(self.embed(x) + self.position)
        return self.main(h), self.aux(h)


def run(seed=7, steps=20):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    initial = SequenceEncoder()
    tokens, positions = batches(seed)
    removed = int(tokens[:128].flatten().mode().values)
    word = PAIRS[removed]
    common = positions & (tokens != removed)
    count = int(common[128:].sum())
    if not count:
        raise ValueError("Empty validation targets")
    order = torch.stack([torch.randperm(128)[:16] for _ in range(steps)])
    for name in ("A", "B", "C"):
        model = deepcopy(initial)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        x, labels = mask(tokens, positions)
        hits = 0
        if name == "C":
            hits = int((x[:128] == removed).sum())
            if not hits:
                raise ValueError("No visible training tokens to remove")
            x = remove(x, word)
            labels[~common] = -100
        auxiliary = targets(x) if name == "B" else None
        for idx in order:
            logits, extra = model(x[idx])
            main = cross_entropy(logits.transpose(1, 2), labels[idx])
            loss = main
            if auxiliary is not None:
                aux = cross_entropy(extra.transpose(1, 2), auxiliary[idx])
                loss = main + aux
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if torch.equal(initial.main.weight, model.main.weight):
            raise RuntimeError("No parameter update")
        model.eval()
        with torch.no_grad():
            predictions = model(x[128:])[0].argmax(-1)
            correct = (predictions == tokens[128:]) & common[128:]
        yield dict(group=name, seed=seed, steps=steps, main_loss=round(main.item(), 6),
                   csp_loss=round(aux.item(), 6) if name == "B" else "",
                   removed=word if name == "C" else "", hits=hits,
                   replacement_rate=round(hits / int((x[:128] != MASK).sum()), 6),
                   targets=count, coverage=count / 32, accuracy=int(correct.sum()) / count)


if __name__ == "__main__":
    rows = list(run())
    folder = Path("outputs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    with (folder / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(folder / "summary.csv")

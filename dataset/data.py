import random

import torch

from tokenizer.kmer import encode


def batches(seed):
    """160 unique random strings, one fixed target position per string."""
    rng = random.Random(seed)
    strings = {}
    while len(strings) < 160:
        strings["".join(rng.choices("ACGT", k=17))] = None
    tokens = torch.tensor([encode(s) for s in strings])
    positions = torch.zeros_like(tokens, dtype=torch.bool)
    for row in positions:
        row[rng.randrange(len(row))] = True
    return tokens, positions

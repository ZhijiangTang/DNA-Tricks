"""Token IDs for overlapping nucleotide pairs and reserved symbols."""
from itertools import product

PAIRS = ["".join(p) for p in product("ACGT", repeat=2)]
IDS = {word: i for i, word in enumerate(PAIRS)}
MASK, CULL, PAD = range(16, 19)


def encode(text):
    return [IDS[text[i:i+2]] for i in range(len(text) - 1)]


def remove(tokens, word):
    return tokens.masked_fill(tokens == IDS[word], CULL)

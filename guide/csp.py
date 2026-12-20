import torch

from tokenizer.kmer import IDS, PAIRS

COMPLEMENT = str.maketrans("ACGT", "TGCA")
REVERSE = torch.tensor([IDS[w.translate(COMPLEMENT)[::-1]] for w in PAIRS])


def targets(inputs):
    """Only visible ordinary tokens contribute to the auxiliary loss."""
    visible = (inputs >= 0) & (inputs < len(PAIRS))
    labels = torch.full_like(inputs, -100)
    labels[visible] = REVERSE[inputs[visible]]
    return labels

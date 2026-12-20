from tokenizer.kmer import MASK, PAIRS


def mask(tokens, positions):
    """Hide the target and overlapping pairs. Only the center is scored."""
    valid = (tokens >= 0) & (tokens < len(PAIRS))
    hidden = positions.clone()
    hidden[:, 1:] |= positions[:, :-1]
    hidden[:, :-1] |= positions[:, 1:]
    inputs = tokens.masked_fill(hidden & valid, MASK)
    labels = tokens.masked_fill(~(positions & valid), -100)
    return inputs, labels

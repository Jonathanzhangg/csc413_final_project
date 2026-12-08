import re


MAX_TOKENS = 256
VOCAB_SIZE = 20_000
PAD_ID = 0
UNK_ID = 1
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*|[^\s]")


def tokenize(text):
    """Keep Unicode word runs, internal apostrophes, and punctuation."""
    return TOKEN_PATTERN.findall(text.lower())

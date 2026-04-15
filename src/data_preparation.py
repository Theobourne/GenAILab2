"""
Dataset preparation: loading, cleaning, and creating character-level and word-level mappings.
"""
import os
import re
import torch
from torch.utils.data import Dataset


def load_text(filepath):
    """Load text from a file."""
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    return text


def clean_text(text):
    """Basic cleaning: normalize whitespace, keep punctuation."""
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ─── Character-Level ──────────────────────────────────────────────────────────

class CharVocab:
    """Character vocabulary with char <-> index mappings."""

    def __init__(self, text):
        self.chars = sorted(list(set(text)))
        self.char_to_idx = {c: i for i, c in enumerate(self.chars)}
        self.idx_to_char = {i: c for i, c in enumerate(self.chars)}
        self.size = len(self.chars)

    def encode(self, text):
        return [self.char_to_idx[c] for c in text if c in self.char_to_idx]

    def decode(self, indices):
        return "".join(self.idx_to_char.get(i, "?") for i in indices)


class CharDataset(Dataset):
    """Dataset for character-level models: returns (input_seq, target_seq)."""

    def __init__(self, text, vocab, seq_length=100):
        self.vocab = vocab
        self.seq_length = seq_length
        self.data = vocab.encode(text)

    def __len__(self):
        return max(0, len(self.data) - self.seq_length)

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_length]
        y = self.data[idx + 1 : idx + self.seq_length + 1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


# ─── Word-Level ───────────────────────────────────────────────────────────────

def tokenize_words(text):
    """Simple word tokenizer that keeps punctuation as separate tokens."""
    tokens = re.findall(r"\w+|[^\w\s]", text)
    return tokens


class WordVocab:
    """Word vocabulary with word <-> index mappings."""

    def __init__(self, tokens, min_freq=1):
        freq = {}
        for t in tokens:
            freq[t] = freq.get(t, 0) + 1

        self.words = ["<UNK>"] + [w for w, c in sorted(freq.items()) if c >= min_freq]
        self.word_to_idx = {w: i for i, w in enumerate(self.words)}
        self.idx_to_word = {i: w for i, w in enumerate(self.words)}
        self.size = len(self.words)
        self.unk_idx = 0

    def encode(self, tokens):
        return [self.word_to_idx.get(t, self.unk_idx) for t in tokens]

    def decode(self, indices):
        tokens = [self.idx_to_word.get(i, "<UNK>") for i in indices]
        # Join with spaces, but attach punctuation to previous word
        result = []
        for t in tokens:
            if t in ".,;:!?)" and result:
                result[-1] += t
            elif t == "(" and result:
                result.append(t)
            else:
                result.append(t)
        return " ".join(result)


class WordDataset(Dataset):
    """Dataset for word-level models: returns (input_seq, target_seq)."""

    def __init__(self, tokens, vocab, seq_length=20):
        self.vocab = vocab
        self.seq_length = seq_length
        self.data = vocab.encode(tokens)

    def __len__(self):
        return max(0, len(self.data) - self.seq_length)

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_length]
        y = self.data[idx + 1 : idx + self.seq_length + 1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def get_dataset_stats(text, tokens):
    """Return basic dataset statistics."""
    return {
        "total_characters": len(text),
        "total_words": len(tokens),
        "unique_characters": len(set(text)),
        "unique_words": len(set(tokens)),
    }

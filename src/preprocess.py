import re
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
import torch


def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_vocab(texts, max_vocab_size=20000):
    counter = Counter()
    for text in texts:
        counter.update(text.split())

    most_common = counter.most_common(max_vocab_size)

    word_to_idx = {"<PAD>": 0, "<UNK>": 1}
    for i, (word, _) in enumerate(most_common, start=2):
        word_to_idx[word] = i

    return word_to_idx


def text_to_sequence(text, word_to_idx):
    return [word_to_idx.get(w, 1) for w in text.split()]


def pad_sequence(seq, max_len):
    return seq[:max_len] if len(seq) >= max_len else seq + [0] * (max_len - len(seq))


def prepare_data(csv_path, max_len=200):
    df = pd.read_csv(csv_path)

    df["sentiment"] = df["sentiment"].map({"positive": 1, "negative": 0})
    df["clean_review"] = df["review"].apply(clean_text)

    word_to_idx = build_vocab(df["clean_review"])

    sequences = df["clean_review"].apply(
        lambda x: text_to_sequence(x, word_to_idx)
    )
    padded = sequences.apply(lambda x: pad_sequence(x, max_len))

    X = np.array(padded.tolist())
    y = df["sentiment"].values

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    return {
        "X_train": torch.tensor(X_train, dtype=torch.long),
        "y_train": torch.tensor(y_train, dtype=torch.long),
        "X_val": torch.tensor(X_val, dtype=torch.long),
        "y_val": torch.tensor(y_val, dtype=torch.long),
        "word_to_idx": word_to_idx,
        "vocab_size": len(word_to_idx),
        "max_len": max_len
    }

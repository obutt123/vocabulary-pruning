"""Vocabulary pruning utilities for text corpora."""

import os
import re
import time
from collections import Counter

import nltk
import numpy as np
import requests
from bs4 import BeautifulSoup
from nltk import pos_tag, sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("averaged_perceptron_tagger", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

LEM = WordNetLemmatizer()
TOP_URL = "https://www.gutenberg.org/browse/scores/top"


def prune_vocab(vocab, freqs, min_count=4, max_percentile=0.99, min_len=3, max_len=20):
    """
    Prune vocabulary by removing:
    - Top (1 - max_percentile) most frequent words (default top 1%)
    - Words occurring fewer than min_count times
    - Stopwords
    - Words shorter than min_len or longer than max_len
    """
    sw = set(stopwords.words("english"))
    sorted_indices = np.argsort(-freqs)
    cutoff = int(len(sorted_indices) * max_percentile)

    keep = []
    for idx in sorted_indices[cutoff:]:
        word, freq = vocab[idx], freqs[idx]
        if freq < min_count:
            continue
        if word in sw:
            continue
        if len(word) < min_len or len(word) > max_len:
            continue
        keep.append((word, int(freq)))

    return sorted(keep, key=lambda x: -x[1])


# --- Optional end-to-end demo on Project Gutenberg top books ---

def wn_pos(tag):
    if tag.startswith("J"):
        return "a"
    if tag.startswith("V"):
        return "v"
    if tag.startswith("N"):
        return "n"
    if tag.startswith("R"):
        return "r"
    return None


def tokenize_lemmatize(text):
    tokens = []
    for sent in sent_tokenize(text):
        words = [w.lower() for w in word_tokenize(sent) if re.search("[a-zA-Z]", w)]
        for w, t in pos_tag(words):
            pos = wn_pos(t)
            tokens.append(LEM.lemmatize(w, pos) if pos else LEM.lemmatize(w))
    return tokens


def strip_gutenberg(text):
    s = text.find("*** START OF THIS PROJECT GUTENBERG EBOOK")
    s = text.find("\n", s) if s != -1 else 0
    e = text.find("*** END OF THIS PROJECT GUTENBERG EBOOK")
    e = e if e != -1 else len(text)
    return text[s:e].strip()


def build_gutenberg_vocab(k=20):
    session = requests.Session()
    session.headers.update({"User-Agent": "vocab-pruning/1.0"})
    soup = BeautifulSoup(session.get(TOP_URL, timeout=15).text, "html.parser")
    heading = soup.find(lambda tag: tag.name in ["h2", "h3", "h4"] and "Top 100 EBooks last 30 days" in tag.text)
    ol = heading.find_next("ol")

    counter = Counter()
    for li in ol.find_all("li", limit=k):
        href = li.find("a")["href"]
        m = re.search(r"/ebooks/(\d+)", href)
        if not m:
            continue
        bid = m.group(1)
        url = f"https://www.gutenberg.org/files/{bid}/{bid}-0.txt"
        r = session.get(url, timeout=20)
        if r.status_code != 200:
            url = f"https://www.gutenberg.org/files/{bid}/{bid}.txt"
            r = session.get(url, timeout=20)
        if r.status_code == 200:
            counter.update(tokenize_lemmatize(strip_gutenberg(r.text)))
            time.sleep(0.5)

    items = counter.most_common()
    vocab = [w for w, _ in items]
    freqs = np.array([c for _, c in items], dtype=float)
    return vocab, freqs


if __name__ == "__main__":
    print("Building vocabulary from Project Gutenberg top-20...")
    vocab, freqs = build_gutenberg_vocab(20)
    pruned = prune_vocab(vocab, freqs)

    print(f"\nOriginal vocab size: {len(vocab)}")
    print(f"Pruned vocab size:   {len(pruned)}")
    print("\nTop-100 words after pruning:")
    for w, f in pruned[:100]:
        print(f"{w}: {f}")
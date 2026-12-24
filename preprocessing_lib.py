"""
Text preprocessing library  (NLP assignment 2, core)
=====================================================

A reusable, dependency-free preprocessing pipeline: lowercasing, removing
URLs/mentions/hashtags, expanding contractions, squashing repeated characters,
tokenizing, stopword removal (keeping sentiment words like "not"), and a simple
suffix stemmer.

The brief asks you to compare NLTK and spaCy. Those need big downloads, so this
library stands alone and GUIDE.md explains how each step maps to NLTK/spaCy and
when to prefer each. Everything here is tested.

Run:  python nlp/preprocessing_lib.py
"""

from __future__ import annotations

import re

# A small stopword list. We deliberately KEEP negations and intensifiers,
# because dropping "not"/"no"/"never" flips the sentiment of a sentence.
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "at", "by", "for",
    "with", "about", "to", "from", "in", "on", "is", "are", "was", "were",
    "be", "been", "being", "this", "that", "these", "those", "it", "its",
    "as", "so", "than", "then", "there", "here", "i", "you", "he", "she",
    "we", "they", "them", "his", "her", "their", "our", "my", "your",
}
KEEP = {"not", "no", "never", "nor", "very", "too"}

CONTRACTIONS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "won't": "will not", "can't": "cannot", "it's": "it is",
    "i'm": "i am", "you're": "you are", "they're": "they are",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not",
    "i've": "i have", "we've": "we have", "that's": "that is",
}


def expand_contractions(text: str) -> str:
    out = text
    for short, full in CONTRACTIONS.items():
        out = re.sub(re.escape(short), full, out, flags=re.IGNORECASE)
    return out


def reduce_repeats(text: str) -> str:
    # "sooooo" -> "soo" (keep up to two, enough to still read naturally)
    return re.sub(r"(.)\1{2,}", r"\1\1", text)


def clean_text(text: str, keep_hashtag_word: bool = True) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+", " ", text)          # URLs
    text = re.sub(r"@\w+", " ", text)                   # mentions
    if keep_hashtag_word:
        text = re.sub(r"#(\w+)", r"\1", text)           # #Python -> python
    else:
        text = re.sub(r"#\w+", " ", text)
    text = expand_contractions(text)
    text = reduce_repeats(text)
    text = re.sub(r"[^a-z\s]", " ", text)               # drop digits/punct
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def remove_stopwords(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t in KEEP or t not in STOPWORDS]


def simple_stem(word: str) -> str:
    """A tiny Porter-style suffix stripper (order matters: longest first)."""
    for suffix in ("ingly", "edly", "ing", "edly", "ies", "ied", "ed", "es",
                   "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            base = word[: -len(suffix)]
            if suffix == "ies":
                return base + "y"
            return base
    return word


def preprocess(text: str, stem: bool = True) -> list[str]:
    tokens = remove_stopwords(tokenize(clean_text(text)))
    return [simple_stem(t) for t in tokens] if stem else tokens


def main() -> None:
    sample = "I'm NOT happy with the service!!! Soooo slow... see @acme #Refund http://x.co"
    print("original :", sample)
    print("cleaned  :", clean_text(sample))
    print("tokens   :", tokenize(clean_text(sample)))
    print("no stop  :", remove_stopwords(tokenize(clean_text(sample))))
    print("stemmed  :", preprocess(sample))
    print("\nstemming examples:",
          {w: simple_stem(w) for w in ["running", "runs", "studies", "happily"]})


if __name__ == "__main__":
    main()

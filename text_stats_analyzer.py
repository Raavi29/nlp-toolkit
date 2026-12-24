"""
Text Statistics Analyzer  (NLP assignment 1)
============================================

A text-analysis tool built with core Python only (regex, collections, numpy) --
no NLP libraries, as the brief requires. It extracts patterns (emails, phones,
URLs, hashtags, dates, currency), computes word/character/sentence statistics,
checks Zipf's law, and builds n-grams.

The functions return plain data so they can be tested. `main()` runs them on a
built-in sample and prints a summary.

Run:  python nlp/text_stats_analyzer.py
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

SAMPLE = """
Contact our team at support@example.com or sales@shop.co.in for help.
Call us on (044) 123-4567, 044-123-4567 or +91-98765-43210 any day.
Visit https://example.com/docs and http://blog.example.org for guides.
Follow #Python and #DataScience, thanks to @alice and @bob for the tips.
The launch is on 05/11/2025, the sale ends 12-25-2025, see you Dec 25, 2025.
Prices start at $100, go up to £50 off, and bundles are €75 this week.
Learning never exhausts the mind. A little learning is a useful thing.
Practice makes progress, and progress makes practice worthwhile.
"""

# --- regex patterns --- #
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?:\+\d{1,3}[-\s]?)?(?:\(\d{2,4}\)[-\s]?|\d{2,4}[-\s])\d{3,5}[-\s]?\d{3,5}")
URL = re.compile(r"https?://[^\s,]+")
HASHTAG = re.compile(r"#\w+")
MENTION = re.compile(r"@\w+")
DATE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b[A-Z][a-z]+ \d{1,2}, \d{4}\b")
CURRENCY = re.compile(r"[$£€]\d+(?:\.\d{2})?")


def extract_patterns(text: str) -> dict[str, list[str]]:
    return {
        "emails": EMAIL.findall(text),
        "phones": [re.sub(r"\s+", "", p) for p in PHONE.findall(text)],
        "urls": URL.findall(text),
        "hashtags": HASHTAG.findall(text),
        "mentions": MENTION.findall(text),
        "dates": DATE.findall(text),
        "currency": CURRENCY.findall(text),
    }


def words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z']+", text.lower())


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def word_stats(text: str) -> dict[str, float]:
    toks = words(text)
    freqs = np.array(list(Counter(toks).values()))
    lengths = np.array([len(w) for w in toks])
    return {
        "total_words": int(len(toks)),
        "unique_words": int(len(set(toks))),
        "avg_word_length": float(lengths.mean()),
        "freq_mean": float(freqs.mean()),
        "freq_median": float(np.median(freqs)),
        "freq_std": float(freqs.std()),
    }


def char_stats(text: str) -> dict[str, float]:
    letters = [c.lower() for c in text if c.isalpha()]
    vowels = sum(1 for c in letters if c in "aeiou")
    consonants = len(letters) - vowels
    return {
        "total_letters": len(letters),
        "vowels": vowels,
        "consonants": consonants,
        "vowel_consonant_ratio": vowels / consonants if consonants else 0.0,
        "most_common": Counter(letters).most_common(1)[0] if letters else ("", 0),
    }


def ngrams(text: str, n: int = 2, top: int = 5) -> list[tuple[tuple[str, ...], int]]:
    toks = words(text)
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return Counter(grams).most_common(top)


def zipf_check(text: str, top: int = 5) -> list[tuple[str, int]]:
    """Zipf's law: the k-th most common word occurs ~ 1/k as often as the 1st."""
    return Counter(words(text)).most_common(top)


def main() -> None:
    print("=== Pattern extraction ===")
    for name, items in extract_patterns(SAMPLE).items():
        print(f"  {name}: {items}")

    print("\n=== Word statistics ===")
    for k, v in word_stats(SAMPLE).items():
        print(f"  {k}: {v}")

    print("\n=== Character statistics ===")
    for k, v in char_stats(SAMPLE).items():
        print(f"  {k}: {v}")

    print("\n=== Top bigrams ===")
    for gram, count in ngrams(SAMPLE, 2):
        print(f"  {' '.join(gram)}: {count}")

    print("\n=== Zipf (top words) ===")
    for word, count in zipf_check(SAMPLE):
        print(f"  {word}: {count}")


if __name__ == "__main__":
    main()

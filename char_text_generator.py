"""
Character-level text generator  (NLP assignment 5, text-generation part)
========================================================================

The assignment's text-generation task uses a character-level LSTM (Keras). That
needs TensorFlow. This file teaches the SAME ideas -- learn which character
tends to follow a context, then sample one at a time, with a "temperature" that
trades coherence for creativity -- using a classical character n-gram Markov
model in pure Python. It runs instantly and is fully testable.

GUIDE.md shows the Keras LSTM version to use once TensorFlow is installed.

Run:  python nlp/char_text_generator.py
"""

from __future__ import annotations

import random
from collections import defaultdict, Counter

# Public-domain style sample (written here, not copied) with simple structure.
CORPUS = (
    "the sun is bright and the sky is blue. "
    "the birds can sing and the wind can blow. "
    "a little learning is a useful thing. "
    "practice makes progress and progress makes practice. "
) * 20


class CharMarkov:
    def __init__(self, order: int = 4):
        self.order = order
        self.table: dict[str, Counter] = defaultdict(Counter)

    def train(self, text: str) -> None:
        for i in range(len(text) - self.order):
            context = text[i:i + self.order]
            nxt = text[i + self.order]
            self.table[context][nxt] += 1

    def _sample_next(self, context: str, temperature: float, rng: random.Random) -> str:
        counts = self.table.get(context)
        if not counts:
            return rng.choice(" etaoinshr")      # fall back to common letters
        chars = list(counts)
        weights = [counts[c] ** (1.0 / max(temperature, 1e-3)) for c in chars]
        # temperature < 1 sharpens toward the most likely char (coherent);
        # temperature > 1 flattens the distribution (more random/creative).
        total = sum(weights)
        r = rng.random() * total
        upto = 0.0
        for c, w in zip(chars, weights):
            upto += w
            if upto >= r:
                return c
        return chars[-1]

    def generate(self, length: int = 200, seed_text: str | None = None,
                 temperature: float = 1.0, seed: int = 42) -> str:
        rng = random.Random(seed)
        start = seed_text or next(iter(self.table))
        out = start[: self.order]
        while len(out) < length:
            context = out[-self.order:]
            out += self._sample_next(context, temperature, rng)
        return out


def build(order: int = 4) -> CharMarkov:
    m = CharMarkov(order=order)
    m.train(CORPUS)
    return m


def main() -> None:
    model = build(order=4)
    for temp in (0.4, 1.0, 1.6):
        print(f"\n--- temperature {temp} ---")
        print(model.generate(length=180, seed_text="the ", temperature=temp))


if __name__ == "__main__":
    main()

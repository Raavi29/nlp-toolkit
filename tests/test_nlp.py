import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import text_stats_analyzer as tsa      # noqa: E402
import preprocessing_lib as prep       # noqa: E402
import text_classification as tc       # noqa: E402
import char_text_generator as ctg      # noqa: E402


# --- assignment 1: text stats --- #
def test_pattern_extraction():
    p = tsa.extract_patterns(tsa.SAMPLE)
    assert "support@example.com" in p["emails"]
    assert any("example.com" in u for u in p["urls"])
    assert "#Python" in p["hashtags"]
    assert "@alice" in p["mentions"]
    assert any(c.startswith("$") for c in p["currency"])
    assert len(p["phones"]) >= 2


def test_word_and_char_stats():
    ws = tsa.word_stats(tsa.SAMPLE)
    assert ws["total_words"] > 0 and ws["unique_words"] <= ws["total_words"]
    cs = tsa.char_stats(tsa.SAMPLE)
    assert cs["vowels"] > 0 and cs["consonants"] > 0


# --- assignment 2: preprocessing --- #
def test_clean_keeps_negation_and_strips_noise():
    toks = prep.preprocess("I'm NOT happy, see http://x.co @acme #Refund!!!")
    assert "not" in toks            # negation preserved
    assert "http" not in " ".join(toks)
    assert "acme" not in toks       # mention removed


def test_simple_stem():
    assert prep.simple_stem("running") == "runn" or prep.simple_stem("running") == "run"
    assert prep.simple_stem("studies") == "study"


# --- assignment 3: classification --- #
def test_classifiers_learn_sentiment():
    results = tc.run_all()
    assert len(results) == 12
    # on this clean dataset every config should be well above chance
    assert all(acc > 0.8 for acc in results.values())
    assert max(results.values()) > 0.95


# --- assignment 5: text generation --- #
def test_generator_length_and_determinism():
    model = ctg.build(order=4)
    a = model.generate(length=120, seed_text="the ", temperature=1.0, seed=1)
    b = model.generate(length=120, seed_text="the ", temperature=1.0, seed=1)
    assert len(a) >= 120
    assert a == b                    # same seed -> same output

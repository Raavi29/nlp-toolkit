# Natural Language Processing — study guide

> **Note on submission.** The NLP briefs say in bold that plagiarised or
> AI-generated code leads to rejection (and affects the certificate/refund).
> Nothing here was submitted for you. Use these files to learn the techniques,
> then write your own code for any submission.

Seven items: the first three build the NLP foundation (and are fully built and
tested here); the later ones move into embeddings, RNNs and transformers (guides
with runnable Keras/gensim sketches, since those need large downloads).

## Setup / run / test
```
pip install -r nlp/requirements.txt
python nlp/text_stats_analyzer.py
python nlp/preprocessing_lib.py
python nlp/text_classification.py
python nlp/char_text_generator.py
pytest nlp/tests        # 6 tests, all pass
```

## Built and tested

| # | File | What it does |
|---|------|--------------|
| 1 | `text_stats_analyzer.py` | Regex extraction (emails, phones, URLs, hashtags, dates, currency), word/char/sentence stats, n-grams, Zipf — core Python only, as the brief requires. |
| 2 | `preprocessing_lib.py` | Reusable clean → tokenize → stopword-removal (keeps negations) → simple stemmer. |
| 3 | `text_classification.py` | BoW vs TF-IDF, unigram vs bigram, across Naive Bayes / Logistic Regression / Linear SVM with 5-fold CV. |
| 5 (gen) | `char_text_generator.py` | Character n-gram Markov generator with temperature sampling — a runnable stand-in for the LSTM text generator. |

### Two lessons worth keeping
- **Keep negations.** `preprocessing_lib` deliberately keeps "not"/"no"/"never".
  Dropping them turns "not good" into "good" and flips the sentiment.
- **Watch your cross-validation split.** The classifier first scored 50% because
  the data was ordered by sentiment word, so each key word sat entirely in one
  fold (held out → out-of-vocabulary). Shuffling fixed it to ~100%. On real
  IMDB expect ~88% — clean templates are easier than real reviews.

## Assignment 2 — NLTK vs spaCy (the comparison the brief wants)
This library stands alone, but here's how each step maps and when to pick which:
- **Tokenizing / stopwords / stemming:** NLTK (`word_tokenize`, `PorterStemmer`,
  `stopwords`) is modular and great for teaching. Our `tokenize`/`simple_stem`
  mirror it.
- **Lemmatization / POS / NER / dependency parse:** spaCy does all of these in
  one fast pass (`nlp(text)` → `token.lemma_`, `token.pos_`, `doc.ents`). Prefer
  spaCy for production pipelines and NER; prefer NLTK for learning and quick
  experiments. Install: `pip install nltk spacy && python -m spacy download en_core_web_sm`.

## Assignment 4 — Word2Vec + GloVe (guide)
Train custom embeddings with gensim (lightweight, installable):
```python
from gensim.models import Word2Vec
model = Word2Vec(sentences, vector_size=100, window=5, min_count=5, sg=1, epochs=10)
model.wv.most_similar("doctor")
model.wv.most_similar(positive=["king", "woman"], negative=["man"])  # analogy
```
GloVe vectors are pre-trained — download `glove.6B.100d.txt` and load into a
dict. For emotion classification, average a sentence's word vectors and feed a
classifier (or an embedding layer in Keras). `text_classification.py`'s TF-IDF
pipeline is the baseline the brief asks you to beat with embeddings.

## Assignment 5 — RNN/LSTM (guide; generator part is built above)
Sentiment with Keras:
```python
from tensorflow import keras
model = keras.Sequential([
    keras.layers.Embedding(vocab_size, 128),
    keras.layers.Bidirectional(keras.layers.LSTM(64)),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(1, activation="sigmoid"),
])
```
For text generation the LSTM replaces our Markov table: it predicts the next
character from the previous N, and you sample with the same temperature idea
`char_text_generator.py` demonstrates (low = coherent, high = creative).

## Assignment 6 — Transformers / BERT (guide)
Fine-tune with HuggingFace:
```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
```
BERT/RoBERTa reach ~90–94% on SST-2 vs ~88% for the LSTM and ~85% for TF-IDF —
that progression (classical → RNN → transformer) is the story of the whole
course.

## Capstone — end-to-end system (guide)
Pick a track (sentiment dashboard / resume parser / content moderation), build a
classical baseline (reuse `text_classification.py`), then an embedding/RNN model,
then a transformer, compare them, and wrap the best one in a Streamlit app. The
three built files here are your Phase-1/Phase-2 baseline; the guide sections
above are the deep-learning phases.

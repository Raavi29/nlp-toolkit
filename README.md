# NLP toolkit

The basic steps of working with text, written out by hand in Python so each one can be read and tested.

| File | What it does |
|---|---|
| `text_stats_analyzer.py` | Pulls emails, phone numbers, links, hashtags, dates and amounts out of text, and counts words, sentences and n-grams. Standard library only |
| `preprocessing_lib.py` | Cleans, splits, removes stopwords and stems. It keeps "not", "no" and "never", because dropping them flips the meaning |
| `text_classification.py` | Compares Naive Bayes, Logistic Regression and a linear SVM, on word counts and TF-IDF, with 5-fold cross-validation |
| `char_text_generator.py` | Generates text one character at a time, with a temperature setting |

## Run it

```
pip install -r requirements.txt
python text_stats_analyzer.py
python text_classification.py
pytest tests        # 6 tests
```

## Limits

The classifier is trained on template sentences made for this project, so its near-perfect score says nothing about real reviews. The [study notes](docs/GUIDE.md) go on to Word2Vec, LSTMs and BERT, which are described there and not built here.

## About this repo

This is a worked project based on a Tutedude course, and I am still studying it. It is coursework, not original research, and nothing here was submitted to the course.

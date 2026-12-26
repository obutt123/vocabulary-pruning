# Vocabulary Pruning

Utilities to clean and prune a text vocabulary by removing stopwords, very short/long tokens, low-frequency words, and the most frequent top 1%.

## Features

- Remove stopwords (NLTK English)
- Remove words shorter than 3 chars or longer than 20 chars
- Remove words occurring fewer than 4 times
- Remove top 1% most frequent words
- End-to-end demo on Project Gutenberg top-20 ebooks

## Setup & Run

```bash
pip install -r requirements.txt
python vocabulary_pruning.py
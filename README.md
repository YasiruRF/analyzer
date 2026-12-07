# Text Analyzer — WhatsApp Chat Analytics & Sentiment Toolkit

A modular Python CLI and library for parsing exported **WhatsApp** conversations and analyzing messaging activity, reply latency, TextBlob/VADER sentiment, and response-rate trends.

---

## Features

- **Robust WhatsApp Parser** (`text_analyzer/parser.py`): Handles 2-digit and 4-digit years, 24-hour and 12-hour (`AM`/`PM`) timestamps, bracketed exports, multi-line messages, and filters `<Media omitted>` / `null` entries.
- **Activity & Latency Metrics** (`text_analyzer/stats.py`): Computes daily message counts, zero-division-safe response rates, average word counts, and reply latency in minutes.
- **Sentiment & Emotion Scoring** (`text_analyzer/sentiment.py`): Computes TextBlob polarity and VADER (`pos`/`neg`/`neu`/`compound`) scores with lazy lexicon loading (no import-time downloads).
- **Predictive Modeling** (`text_analyzer/model.py`): Trains a leakage-free `RandomForestClassifier` on VADER, word-count, and response-time features with sample-size and class-balance guards.
- **Visualizations** (`text_analyzer/visualizer.py`): Exports non-blocking PNG charts (`daily_trends.png`, `emotion_summary.png`) or displays interactive plots.

---

## Tech Stack

- **Language**: Python 3.10+
- **Visualization**: `matplotlib`
- **NLP & ML**: `textblob`, `nltk` (VADER), `scikit-learn`
- **Testing**: `pytest`

---

## Setup & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run from the CLI

```bash
# Activity & response latency summary + PNG charts
python -m text_analyzer path/to/chat.txt --you "Alice" --friend "Bob" --save-plots plots/

# Include TextBlob + VADER sentiment, outcome heuristic, and Random Forest model
python -m text_analyzer path/to/chat.txt --you "Alice" --friend "Bob" --sentiment --message "Want to grab coffee?" --train-model
```

### 3. Run Tests

```bash
pytest -v
```

---

## Project Structure

```text
text-analyzer/
├── text_analyzer/
│   ├── __init__.py
│   ├── __main__.py      # CLI entrypoint (`python -m text_analyzer`)
│   ├── cli.py           # Argument parsing & pipeline orchestration
│   ├── parser.py        # Multi-format WhatsApp chat parser
│   ├── stats.py         # Daily stats & reply latency calculations
│   ├── sentiment.py     # TextBlob + lazy VADER analysis & outcome heuristic
│   ├── model.py         # Leakage-free Random Forest classifier
│   └── visualizer.py    # Matplotlib chart generation
├── tests/
│   └── test_analyzer.py # Unit & CLI tests using synthetic fixtures
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## What I Built & Learned

- Refactored monolithic prototype scripts into a typed, modular Python package with clean separation between parsing, analytics, ML, and plotting.
- Fixed real-world bugs including multi-line WhatsApp parsing, zero-division in daily response rates, implicit global state, and ML target leakage.

---

## License

MIT License — see [LICENSE](LICENSE).

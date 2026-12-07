# Text Analyzer — Psychology-Backed Chat & Rapport Intelligence

A local-first **WhatsApp chat analyzer**, **CLI**, and **interactive web dashboard** grounded in interpersonal communication psychology—evaluating mutual interest, conversational reciprocity, linguistic matching, and reply-latency trends.

---

## Psychology Framework (0–100 Rapport Index)

Instead of relying on naive single-message sentiment polarity, `text_analyzer` scores five evidence-based communication dimensions:

1. **Linguistic Style Matching (LSM, 25%)**: Compares function-word usage (pronouns, articles, prepositions, auxiliaries, conjunctions, negations) based on James Pennebaker's verbal-mimicry research.
2. **Reciprocity & Investment (25%)**: Measures conversation-session initiation balance (after ≥4h gaps), word-length ratio, and single-word dry-reply rate.
3. **Bids for Connection & Questions (20%)**: Inspired by John Gottman's *bids* research—tracks question reciprocity and how often the other person "turns toward" your questions with substantive replies.
4. **Response Latency & Trend (15%)**: Evaluates median reply latency and whether reply speed is improving or slowing down over time (University of Kansas CMC studies).
5. **Warmth & Positivity Ratio (15%)**: Measures positive/warmth cues (emojis, exclamation marks, affirmative language) relative to dry/negative cues, plus a sample-size confidence indicator (`low` / `medium` / `high`).

---

## Features

- **Interactive Web Dashboard (`--serve`)**: Drag-and-drop any WhatsApp `.txt` export (100% local, nothing leaves your machine) or click **Load Sample Chat**, auto-detect participants, and inspect the 0–100 Rapport Index, 5 dimension cards, and daily activity chart.
- **Multi-Format Parser** (`text_analyzer/parser.py`): Supports 2/4-digit years, 24h & 12h AM/PM, bracketed timestamps, and multi-line messages.
- **CLI & PNG Charts** (`text_analyzer/cli.py`): Terminal rapport summary, Matplotlib PNG exports (`--save-plots`), optional TextBlob + VADER sentiment (`--sentiment`), and leakage-free Random Forest modeling (`--train-model`).

---

## Tech Stack

- **Backend & CLI**: Python 3.10+ (`http.server`, `dataclasses`, `argparse`)
- **Frontend**: Vanilla HTML5, CSS3, JavaScript + Canvas charts
- **Visualization & Optional NLP**: `matplotlib`, `textblob`, `nltk`, `scikit-learn`
- **Testing**: `pytest`

---

## Setup & Usage

### 1. Launch the Web UI (Zero Extra Dependencies Required)

```bash
python -m text_analyzer --serve --port 8000
```

Open `http://127.0.0.1:8000` in your browser, drop an exported WhatsApp `.txt` file (or click **Load Sample Chat**), and click **Analyze Rapport**.

### 2. Run from the CLI

```bash
# Rapport Index + daily activity summary + PNG charts
python -m text_analyzer path/to/chat.txt --you "Alice" --friend "Bob" --save-plots plots/

# Optional: install NLP/ML extras for --sentiment, --save-plots, and --train-model
pip install -r requirements-ml.txt
python -m text_analyzer path/to/chat.txt --you "Alice" --friend "Bob" --sentiment --train-model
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
│   ├── __main__.py      # CLI & server entrypoint
│   ├── cli.py           # Argument parsing & terminal report
│   ├── parser.py        # Multi-format WhatsApp chat parser
│   ├── psychology.py    # 5-dimension rapport & interest scoring engine
│   ├── stats.py         # Daily stats & reply latency calculations
│   ├── sentiment.py     # TextBlob + lazy VADER analysis
│   ├── model.py         # Leakage-free Random Forest classifier
│   ├── visualizer.py    # Matplotlib chart generation
│   ├── server.py        # Local ThreadingHTTPServer + JSON API
│   └── web/
│       └── index.html   # Interactive frontend dashboard
├── tests/
│   └── test_analyzer.py # Unit, API, and CLI tests
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## License

MIT License — see [LICENSE](LICENSE).

# Text Analyzer — Two-Axis Rapport & Romantic Compatibility Engine

A local-first **WhatsApp chat analyzer**, **CLI**, and **Apple-inspired responsive web app** (Vercel-ready) grounded in peer-reviewed interpersonal communication and relationship psychology—explicitly distinguishing **platonic friendliness** from **romantic escalation**.

---

## Two-Axis Psychology Framework

### Axis 1: General Rapport & Friendliness (0–100)
1. **Linguistic Style Matching (LSM, 25%)**: Function-word alignment across pronouns, articles, prepositions, auxiliaries, conjunctions, and negations.
2. **Reciprocity & Investment (25%)**: Session initiation balance (after ≥4h gaps), word-length ratio, and 1-word dry-reply penalty.
3. **Bids for Connection & Questions (20%)**: Question reciprocity and how often they "turn toward" your bids with substantive replies.
4. **Response Latency & Trend (15%)**: Median reply latency and whether reply speed is speeding up or slowing down over time.
5. **Warmth & Positivity Ratio (15%)**: Affirmative/warmth cues vs. dry/negative cues.

### Axis 2: Romantic Differentiation Beyond Friendliness (0–100)
1. **Dyadic vs. Group/Platonic Framing (30%)**: Exclusive singular framing (`"with you"`, `"just us"`, `"miss you"`) vs. platonic/group markers (`"bro"`, `"dude"`, `"you guys"`, `"everyone"`).
2. **Self-Disclosure Depth (25%)**: Personal and emotional vulnerability cues vs. purely logistical/surface chat.
3. **Chronemic Rituals & Synchronous Presence (25%)**: Late-night / early-morning transition texts (`22:00–02:00`, `05:00–08:00`) and rapid-fire back-and-forth bursts.
4. **High-Affinity & Escalation Cues (20%)**: Romantic/affectionate emojis and explicit 1-on-1 meetup escalation phrases, separated from ordinary friendly emojis.

---

## Research & Books Cited

1. **Ireland, M. E., Slatcher, R. B., Eastwick, P. W., Scissors, L. E., Finkel, E. J., & Pennebaker, J. W. (2011).** *Language Style Matching Predicts Relationship Initiation and Stability.* *Psychological Science*, 22(1), 39–44.
2. **Hall, J. A., Carter, S., Cody, M. J., & Albright, J. M. (2010).** *Individual Differences in the Communication of Romantic Interest: Development of the Flirting Styles Inventory.* *Communication Quarterly*, 58(4), 365–393; & **Hall, J. A. (2013).** *The Five Flirting Styles*.
3. **Gottman, J. M., & Silver, N. (1999).** *The Seven Principles for Making Marriage Work* (5:1 positivity ratio & turning toward bids for connection).
4. **Altman, I., & Taylor, D. A. (1973).** *Social Penetration: The Development of Interpersonal Relationships* (breadth vs. depth of self-disclosure).
5. **Walther, J. B. (1996).** *Computer-Mediated Communication: Impersonal, Interpersonal, and Hyperpersonal Interaction.* *Communication Research*, 23(1), 3–43.

---

## Setup & Usage

### 1. Launch the Web UI Locally

```bash
python -m text_analyzer --serve --port 8000
```

Open `http://127.0.0.1:8000`, drop an exported WhatsApp `.txt` file (or click **Load Sample Chat**), and click **Analyze Compatibility**.

### 2. Deploy on Vercel
- **Root Directory**: `.` (repository root)
- **Framework Preset**: `Other`
- `public/index.html` is served from Vercel's Edge CDN, and `/api/*` routes to `api/index.py` (using 100% Python stdlib).

### 3. Run from the CLI & Tests

```bash
python -m text_analyzer path/to/chat.txt --you "Alice" --friend "Bob" --save-plots plots/
pytest -v
```

---

## License

MIT License — see [LICENSE](LICENSE).

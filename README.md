# 🕵️‍♂️ TEXT ANALYZER // BUREAU OF DELULU INTELLIGENCE (BDI)

> **CLASSIFICATION:** `TOP SECRET // EYES ONLY // DO NOT TEXT YOUR EX`  
> **MISSION:** Scientifically determine whether your crush actually likes you back, or if you are hallucinating a marriage out of a single `"haha yeah"` at 11:42 PM.

A local-first **WhatsApp chat forensics engine**, **CLI**, and **unhinged CIA/NSA conspiracy-board web app** (Vercel-ready) powered by **actual peer-reviewed communication & relationship psychology**—engineered to separate **platonic homie vibes** from **legitimate romantic escalation** before you fumble your dignity.

---

## 🧠 Why This Exists (Classified Briefing)

Most people ask their group chat: *"They replied in 4 minutes with 😂, are we basically engaged?"*  
Your friends will lie to you. **Math will not.**

This engine runs a **Two-Axis Psychological Threat Assessment** on your exported WhatsApp `.txt` logs—complete with turn-based double-text grouping, overnight sleep-gap exclusion, negation-aware phrase forensics, relative latency pacing, unprompted vs. mirrored rizz detection, Bayesian small-sample smoothing, and recency momentum tracking.

---

## 📡 The Two-Axis Forensics Engine

### Axis 1: General Rapport & Homie Energy (0–100)
1. **Linguistic Style Matching (LSM, 25%)**: Active-category function-word synchronization (pronouns, articles, prepositions, auxiliaries, conjunctions, negations). Literally measures if you share the same two braincells.
2. **Reciprocity & Investment (25%)**: Session initiation balance (after ≥4h gaps), median words-per-turn ratio, and a smart dry-reply detector (penalizes `"k"` / `"busy"`, spares `"😍😍❤️"` and `"7pm"`).
3. **Bids for Connection & Questions (20%)**: Weights personal curiosity (`"how was your day?"`) higher than logistical pings (`"which room?"`) and measures how often they turn *toward* your bids instead of leaving you on emotional read.
4. **Response Latency, Relative Pacing & Trend (15%)**: Median reply speed (excluding overnight sleep gaps), compared against *your* own reply speed, plus whether they're speeding up or soft-ghosting you.
5. **Warmth & Positivity Ratio (15%)**: Negation-aware warmth vs. dry/negative cues, blended with Bayesian warmth density so 4 nice words in 500 dry texts can't fake a 100/100.

### Axis 2: Romantic Escalation Beyond Friendliness (0–100)
1. **Dyadic vs. Bro-Zone Framing (30%)**: Exclusive framing (`"with you"`, `"just us"`, `"miss you"`) vs. lethal platonic boundary markers (`"bro"`, `"dude"`, `"you guys"`, `"everyone"`). Unprompted cues outscore polite mirroring.
2. **Self-Disclosure Depth (25%)**: Real emotional vulnerability vs. surface-level weather updates.
3. **Chronemic Rituals & Synchronous Presence (25%)**: Late-night / early-morning comms (`22:00–02:00`, `05:00–08:00`) and rapid-fire back-and-forth bursts.
4. **High-Affinity & Escalation Cues (20%)**: Romantic emojis (Unicode-safe—no `☀️` false positives) and explicit 1-on-1 meetup phrases, with negation guards (`"not a date"` won't fool the radar).

### Bonus Intelligence Modules
- **Momentum Trajectory**: Compares the last 35% of the chat against the first 65% to detect `heating_up` vs. `cooling_off` (and automatically revokes your Green Light if the signal is dying).
- **Multi-Factor Confidence**: Won't give `"HIGH"` confidence to 90 messages from one hyperactive afternoon—requires message volume, active days spanned, and multiple sessions.
- **🚨 Emergency Panic Button (Web UI)**: Crush walked behind your desk? Hit **PANIC** to instantly camouflage the screen as a soul-crushing *Q3 Enterprise Synergy KPI Spreadsheet*.

---

## 📚 Declassified Academic Sources (Yes, The Science Is Real)

1. **Ireland, M. E., Slatcher, R. B., Eastwick, P. W., Scissors, L. E., Finkel, E. J., & Pennebaker, J. W. (2011).** *Language Style Matching Predicts Relationship Initiation and Stability.* *Psychological Science*, 22(1), 39–44.
2. **Hall, J. A., Carter, S., Cody, M. J., & Albright, J. M. (2010).** *Individual Differences in the Communication of Romantic Interest: Development of the Flirting Styles Inventory.* *Communication Quarterly*, 58(4), 365–393; & **Hall, J. A. (2013).** *The Five Flirting Styles*.
3. **Gottman, J. M., & Silver, N. (1999).** *The Seven Principles for Making Marriage Work* (5:1 positivity ratio & turning toward bids for connection).
4. **Altman, I., & Taylor, D. A. (1973).** *Social Penetration: The Development of Interpersonal Relationships* (breadth vs. depth of self-disclosure).
5. **Walther, J. B. (1996).** *Computer-Mediated Communication: Impersonal, Interpersonal, and Hyperpersonal Interaction.* *Communication Research*, 23(1), 3–43.

---

## 🚀 Field Deployment & Operations

### 1. Launch the Classified Web Bunker Locally

```bash
python -m text_analyzer --serve --port 8000
```

Open `http://127.0.0.1:8000`, drop an exported WhatsApp `.txt` intercept (or click **INJECT SAMPLE INTERCEPT**), and smash **RUN DELULU DIAGNOSTICS**.

> **OPSEC Note:** Runs on 100% Python stdlib, zero database, zero chat storage, CSP + security headers locked down, and 10 MiB payload caps.

### 2. Deploy on Vercel
- **Root Directory**: `.` (repository root)
- **Framework Preset**: `Other`
- `public/index.html` is served from Vercel's Edge CDN, and `/api/*` routes to `api/index.py` (100% Python stdlib).

### 3. CLI Forensics & Test Suite

```bash
# Run CLI dossier (optional plots require: pip install -r requirements-ml.txt)
python -m text_analyzer path/to/chat.txt --you "Alice" --friend "Bob" --save-plots plots/

# Verify all 22 forensics & security tests
pytest -v
```

---

## 📜 License

MIT License — see [LICENSE](LICENSE). Not responsible for emotional damage, premature confessions, or being called `"bro"`.

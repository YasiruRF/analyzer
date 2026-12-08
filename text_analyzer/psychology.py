from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import re
from statistics import median

from text_analyzer.parser import ChatMessage
from text_analyzer.stats import compute_response_times

_WORD_RE = re.compile(r"[a-z']+")
_UNICODE_WORD_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*", re.UNICODE)
_SMART_QUOTE_TRANSLATION = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u02bc": "'",
    "\u201c": '"',
    "\u201d": '"',
})
_NEGATION_WORDS = {
    "no", "not", "never", "neither", "nor",
    "dont", "don't", "cant", "can't", "wont", "won't",
    "didnt", "didn't", "isnt", "isn't", "arent", "aren't",
    "wasnt", "wasn't", "without",
}
_CLAUSE_BREAK_RE = re.compile(r"[.!?,;\n]")
_TURN_GAP_SECONDS = 300
_PRIOR_SMOOTHING = 4.0

# Pennebaker & Ireland (2011) function-word categories for Linguistic Style Matching (LSM)
_FUNCTION_CATEGORIES: dict[str, set[str]] = {
    "personal_pronouns": {"i", "me", "my", "mine", "you", "your", "yours", "we", "us", "our", "ours", "they", "them", "their"},
    "articles": {"a", "an", "the"},
    "prepositions": {"in", "on", "at", "to", "for", "with", "of", "from", "by", "about", "into", "through"},
    "auxiliaries": {"am", "is", "are", "was", "were", "be", "been", "being", "do", "does", "did", "have", "has", "had", "will", "would", "can", "could", "should"},
    "conjunctions": {"and", "but", "or", "so", "because", "if", "while", "though", "yet"},
    "negations": {"no", "not", "never", "neither", "nor", "dont", "don't", "cant", "can't", "wont", "won't", "isnt", "isn't"},
}

_POSITIVE_CUES = {
    "haha", "hahaha", "lol", "lmao", "yay", "yes", "yeah", "awesome", "great", "good",
    "love", "loved", "like", "nice", "sweet", "amazing", "happy", "glad", "excited",
    "fun", "cool", "sure", "definitely", "totally", "thanks", "thank", "appreciate",
    "miss", "missed", "cute", "adorable", "best", "perfect", "pretty", "handsome",
    "goodnight", "morning", "wish", "enjoyed",
}

_NEGATIVE_OR_DRY_CUES = {
    "k", "kk", "ok", "okay", "meh", "nah", "nope", "busy", "later", "whatever",
    "idk", "fine", "bye", "stop", "annoying", "tired", "cant", "can't", "won't",
    "sorry", "ugh", "bad", "hate", "boring",
}

# Ordinary friendly emojis vs. high-affinity / romantic emojis.
# Note: Stored as tuples of strings (not character sets) so multi-codepoint emojis
# like "❤️" (U+2764 + U+FE0F) never leak U+FE0F into unrelated emojis (e.g. ☀️, ✈️).
_FRIENDLY_EMOJIS: tuple[str, ...] = ("😊", "😁", "😄", "😂", "🤣", "🙌", "🎉", "👍", "🥳", "😌", "🤗")
_ROMANTIC_EMOJIS: tuple[str, ...] = ("😍", "🥰", "😘", "❤", "💕", "💖", "💗", "💓", "💘", "🥺", "😉", "✨")
_ALL_WARM_EMOJIS: tuple[str, ...] = _FRIENDLY_EMOJIS + _ROMANTIC_EMOJIS

# Platonic / group boundary markers (Hall 2010/2013; Social Penetration dyadic vs group framing)
_PLATONIC_MARKERS = {
    "bro", "dude", "mate", "bestie", "pal", "buddy", "homie", "fam", "sis",
}
_GROUP_PHRASES = ("you guys", "everyone", "the group", "all of us", "whole squad", "team")

# Dyadic exclusive & 1-on-1 escalation phrases
_DYADIC_PHRASES = (
    "with you", "just us", "miss you", "missed you", "thinking of you", "wish you",
    "only you", "between us", "you and me", "tell you", "see you",
)
_ESCALATION_PHRASES = (
    "hang out", "grab coffee", "get coffee", "go out", "next week", "this weekend",
    "free tonight", "free tomorrow", "count me in", "would love", "i'd love",
    "let's meet", "lets meet", "dinner", "facetime", "call me", "goodnight",
    "sweet dreams", "cant wait", "can't wait", "date",
)

# Social Penetration Theory (Altman & Taylor, 1973): emotional/personal vulnerability markers
_DISCLOSURE_MARKERS = (
    "honestly", "feel like", "i feel", "scared", "nervous", "anxious", "stressed",
    "overwhelmed", "trust", "grateful", "means a lot", "opened up", "vulnerable",
    "proud of", "my family", "growing up", "insecurity", "dream", "appreciate you",
)


def _compile_phrase_patterns(phrases: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(rf"\b{re.escape(p)}\b") for p in phrases)


_GROUP_PATTERNS = _compile_phrase_patterns(_GROUP_PHRASES)
_DYADIC_PATTERNS = _compile_phrase_patterns(_DYADIC_PHRASES)
_ESCALATION_PATTERNS = _compile_phrase_patterns(_ESCALATION_PHRASES)
_DISCLOSURE_PATTERNS = _compile_phrase_patterns(_DISCLOSURE_MARKERS)

_PERSONAL_QUESTION_PATTERNS = _compile_phrase_patterns((
    "how are", "how was", "how did", "how do you", "what are you", "what do you",
    "what did you", "why did", "why do", "tell me", "are you free", "want to",
    "wanna", "would you", "feeling", "your day", "your weekend", "up to",
))
_LOGISTICAL_QUESTION_PATTERNS = _compile_phrase_patterns((
    "what time", "where is", "where are", "which one", "did you send",
    "can you send", "what's the link", "whats the link", "what page", "which room",
))
_CLOSED_QUESTION_PATTERNS = _compile_phrase_patterns((
    "what time", "where", "when", "which", "did you", "are you", "can you", "is it",
))

_SESSION_GAP_SECONDS = 4 * 3600

CITATIONS: list[dict[str, str]] = [
    {
        "authors": "Ireland, M. E., Slatcher, R. B., Eastwick, P. W., Scissors, L. E., Finkel, E. J., & Pennebaker, J. W. (2011)",
        "title": "Language Style Matching Predicts Relationship Initiation and Stability",
        "source": "Psychological Science, 22(1), 39–44",
    },
    {
        "authors": "Hall, J. A., Carter, S., Cody, M. J., & Albright, J. M. (2010) / Hall, J. A. (2013)",
        "title": "Individual Differences in the Communication of Romantic Interest / The Five Flirting Styles",
        "source": "Communication Quarterly, 58(4), 365–393",
    },
    {
        "authors": "Gottman, J. M., & Silver, N. (1999)",
        "title": "The Seven Principles for Making Marriage Work (5:1 Ratio & Bids for Connection)",
        "source": "Three Rivers Press / University of Washington Love Lab",
    },
    {
        "authors": "Altman, I., & Taylor, D. A. (1973)",
        "title": "Social Penetration: The Development of Interpersonal Relationships",
        "source": "Holt, Rinehart & Winston",
    },
    {
        "authors": "Walther, J. B. (1996)",
        "title": "Computer-Mediated Communication: Impersonal, Interpersonal, and Hyperpersonal Interaction",
        "source": "Communication Research, 23(1), 3–43",
    },
]


@dataclass(frozen=True)
class RapportReport:
    overall_score: float
    romantic_signal_score: float
    confidence: str
    verdict: str
    confession_readiness: str
    interpretation: str
    lsm_score: float
    reciprocity_score: float
    bids_score: float
    latency_score: float
    warmth_score: float
    dyadic_score: float
    disclosure_score: float
    chronemic_score: float
    affinity_score: float
    green_flags: list[str]
    caution_flags: list[str]
    citations: list[dict[str, str]]
    details: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class _Turn:
    sender: str
    start_ts: datetime
    end_ts: datetime
    text: str
    message_count: int


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def _normalize_text(text: str) -> str:
    return text.translate(_SMART_QUOTE_TRANSLATION).lower()


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(_normalize_text(text))


def _count_words(text: str) -> int:
    """Count Unicode words (supports accented/non-English words)."""
    return len(_UNICODE_WORD_RE.findall(text.translate(_SMART_QUOTE_TRANSLATION)))


def _has_emoji(text: str, emojis: tuple[str, ...]) -> bool:
    return any(em in text for em in emojis)


def _is_dry_turn(turn: _Turn, prev_turn: _Turn | None, your_name: str) -> bool:
    """Return True if a friend turn is genuinely dry (not an emoji reaction or direct answer)."""
    if _has_emoji(turn.text, _ALL_WARM_EMOJIS):
        return False
    word_count = _count_words(turn.text)
    if word_count > 1:
        return False
    if word_count == 1 and "!" in turn.text:
        return False
    tokens = _tokenize(turn.text)
    if (
        prev_turn is not None
        and prev_turn.sender == your_name
        and "?" in prev_turn.text
        and _count_phrase_hits(_normalize_text(prev_turn.text), _CLOSED_QUESTION_PATTERNS) > 0
        and not any(tok in _NEGATIVE_OR_DRY_CUES for tok in tokens)
        and (word_count == 1 or any(ch.isdigit() for ch in turn.text))
    ):
        return False
    return True


def _is_negated_prefix(prefix: str) -> bool:
    """Return True if a negation word appears within 3 tokens before a match in the same clause."""
    clause = _CLAUSE_BREAK_RE.split(prefix)[-1]
    preceding = _WORD_RE.findall(clause)[-3:]
    return any(tok in _NEGATION_WORDS for tok in preceding)


def _count_phrase_hits(
    normalized_text: str,
    patterns: tuple[re.Pattern[str], ...],
    *,
    check_negation: bool = False,
) -> int:
    hits = 0
    for pattern in patterns:
        for match in pattern.finditer(normalized_text):
            if check_negation and _is_negated_prefix(normalized_text[: match.start()]):
                continue
            hits += 1
            break  # Count at most once per phrase per message
    return hits


def _group_turns(
    messages: list[ChatMessage],
    your_name: str,
    friend_name: str,
    max_gap_seconds: int = _TURN_GAP_SECONDS,
) -> list[_Turn]:
    """Collapse consecutive same-sender bursts (within max_gap_seconds) into turns."""
    turns: list[_Turn] = []
    for msg in messages:
        if msg.sender not in (your_name, friend_name):
            continue
        if turns and turns[-1].sender == msg.sender:
            gap = (msg.timestamp - turns[-1].end_ts).total_seconds()
            if 0 <= gap <= max_gap_seconds:
                prev = turns[-1]
                turns[-1] = _Turn(
                    sender=prev.sender,
                    start_ts=prev.start_ts,
                    end_ts=msg.timestamp,
                    text=f"{prev.text}\n{msg.message}",
                    message_count=prev.message_count + 1,
                )
                continue
        turns.append(
            _Turn(
                sender=msg.sender,
                start_ts=msg.timestamp,
                end_ts=msg.timestamp,
                text=msg.message,
                message_count=1,
            )
        )
    return turns


def compute_lsm(your_msgs: list[ChatMessage], friend_msgs: list[ChatMessage]) -> float:
    """Compute Pennebaker Linguistic Style Matching (0-100) across active function-word categories."""
    your_tokens = [tok for m in your_msgs for tok in _tokenize(m.message)]
    friend_tokens = [tok for m in friend_msgs for tok in _tokenize(m.message)]
    if not your_tokens or not friend_tokens:
        return 50.0

    category_scores: list[float] = []
    for words in _FUNCTION_CATEGORIES.values():
        p_you = sum(1 for t in your_tokens if t in words) / len(your_tokens)
        p_friend = sum(1 for t in friend_tokens if t in words) / len(friend_tokens)
        if p_you == 0.0 and p_friend == 0.0:
            continue
        denom = p_you + p_friend + 0.0001
        lsm_cat = 1.0 - (abs(p_you - p_friend) / denom)
        category_scores.append(max(0.0, lsm_cat))

    if not category_scores:
        return 50.0
    return round((sum(category_scores) / len(category_scores)) * 100.0, 1)


def _compute_reciprocity(
    messages: list[ChatMessage], your_name: str, friend_name: str
) -> tuple[float, dict[str, object]]:
    """Evaluate initiation balance (after >=4h gaps) and turn-based word-volume balance."""
    turns = _group_turns(messages, your_name, friend_name)
    your_turns = [t for t in turns if t.sender == your_name]
    friend_turns = [t for t in turns if t.sender == friend_name]
    if not your_turns or not friend_turns:
        return 0.0, {
            "your_initiations": 0,
            "friend_initiations": 0,
            "friend_initiation_share": 0.0,
            "your_avg_words": 0.0,
            "friend_avg_words": 0.0,
            "word_ratio": 0.0,
            "friend_one_word_rate": 0.0,
        }

    your_init = 0
    friend_init = 0
    prev_ts = None
    for turn in turns:
        if prev_ts is None or (turn.start_ts - prev_ts).total_seconds() >= _SESSION_GAP_SECONDS:
            if turn.sender == your_name:
                your_init += 1
            elif turn.sender == friend_name:
                friend_init += 1
        prev_ts = turn.end_ts

    total_init = your_init + friend_init
    friend_init_share = (friend_init / total_init) if total_init > 0 else 0.5
    init_score = _clamp(100.0 - abs(friend_init_share - 0.5) * 160.0)

    your_med_words = float(median(_count_words(t.text) for t in your_turns))
    friend_med_words = float(median(_count_words(t.text) for t in friend_turns))
    word_ratio = (friend_med_words / your_med_words) if your_med_words > 0 else 1.0
    if word_ratio < 1.0:
        volume_score = _clamp(word_ratio * 100.0)
    elif word_ratio <= 1.8:
        volume_score = 100.0
    else:
        volume_score = _clamp(100.0 - (word_ratio - 1.8) * 20.0)

    dry_turns = 0
    for idx, turn in enumerate(turns):
        if turn.sender == friend_name:
            prev_turn = turns[idx - 1] if idx > 0 else None
            if _is_dry_turn(turn, prev_turn, your_name):
                dry_turns += 1
    dry_rate = dry_turns / len(friend_turns)
    dry_penalty = dry_rate * 35.0

    score = _clamp(0.45 * init_score + 0.55 * volume_score - dry_penalty)
    return round(score, 1), {
        "your_initiations": your_init,
        "friend_initiations": friend_init,
        "friend_initiation_share": round(friend_init_share, 2),
        "your_avg_words": round(your_med_words, 1),
        "friend_avg_words": round(friend_med_words, 1),
        "word_ratio": round(word_ratio, 2),
        "friend_one_word_rate": round(dry_rate, 2),
    }


def _compute_bids(
    messages: list[ChatMessage], your_name: str, friend_name: str
) -> tuple[float, dict[str, object]]:
    """Evaluate Gottman-style bids using turns and personal vs logistical question weighting."""
    turns = _group_turns(messages, your_name, friend_name)
    friend_turns = [t for t in turns if t.sender == friend_name]
    if not friend_turns:
        return 0.0, {
            "friend_question_rate": 0.0,
            "personal_questions": 0,
            "your_bids_measured": 0,
            "bid_turn_toward_rate": 0.0,
        }

    weighted_questions = 0.0
    personal_questions = 0
    for turn in friend_turns:
        if "?" not in turn.text:
            continue
        norm = _normalize_text(turn.text)
        is_logistical = _count_phrase_hits(norm, _LOGISTICAL_QUESTION_PATTERNS) > 0
        is_personal = _count_phrase_hits(norm, _PERSONAL_QUESTION_PATTERNS) > 0
        if is_personal and not is_logistical:
            weighted_questions += 1.25
            personal_questions += 1
        elif is_logistical and _count_words(turn.text) <= 8:
            weighted_questions += 0.5
        elif _count_words(turn.text) >= 6 and not is_logistical:
            weighted_questions += 1.15
            personal_questions += 1
        else:
            weighted_questions += 1.0

    friend_q_rate = min(1.0, weighted_questions / len(friend_turns))
    q_score = _clamp((friend_q_rate / 0.20) * 100.0)

    your_bids = 0
    turned_toward = 0
    for idx in range(len(turns) - 1):
        curr = turns[idx]
        nxt = turns[idx + 1]
        if curr.sender == your_name and "?" in curr.text and nxt.sender == friend_name:
            your_bids += 1
            if _count_words(nxt.text) >= 3 or "?" in nxt.text or _has_emoji(nxt.text, _ALL_WARM_EMOJIS):
                turned_toward += 1

    turn_rate = (turned_toward / your_bids) if your_bids > 0 else 0.5
    turn_score = _clamp((turn_rate / 0.85) * 100.0)

    score = round(0.5 * q_score + 0.5 * turn_score, 1)
    return score, {
        "friend_question_rate": round(friend_q_rate, 2),
        "personal_questions": personal_questions,
        "your_bids_measured": your_bids,
        "bid_turn_toward_rate": round(turn_rate, 2),
    }


def _compute_latency(
    messages: list[ChatMessage], your_name: str, friend_name: str
) -> tuple[float, dict[str, object]]:
    """Score median latency, relative pacing vs your own speed, and trend over time."""
    latencies = [x for x in compute_response_times(messages, your_name, friend_name) if x is not None]
    your_latencies = [x for x in compute_response_times(messages, friend_name, your_name) if x is not None]
    if not latencies:
        return 50.0, {
            "median_reply_minutes": None,
            "your_median_reply_minutes": round(float(median(your_latencies)), 1) if your_latencies else None,
            "latency_ratio": None,
            "latency_trend": "insufficient_data",
        }

    med = float(median(latencies))
    if med <= 5.0:
        speed_score = 100.0
    elif med <= 30.0:
        speed_score = 100.0 - (med - 5.0) * 1.0
    elif med <= 180.0:
        speed_score = 75.0 - (med - 30.0) * 0.25
    else:
        speed_score = max(10.0, 37.5 - (med - 180.0) * 0.05)

    your_med = float(median(your_latencies)) if your_latencies else None
    latency_ratio = (max(1.0, med) / max(1.0, your_med)) if your_med is not None else None
    rel_bonus = 0.0
    if latency_ratio is not None:
        if latency_ratio <= 0.85:
            rel_bonus = 6.0
        elif latency_ratio <= 1.25:
            rel_bonus = 2.0
        elif latency_ratio >= 2.5 and med > 20.0:
            rel_bonus = -8.0

    trend = "steady"
    trend_bonus = 0.0
    if len(latencies) >= 6:
        mid = len(latencies) // 2
        early_ref = max(1.0, float(median(latencies[:mid])))
        late_med = float(median(latencies[mid:]))
        if late_med < early_ref * 0.8:
            trend = "faster"
            trend_bonus = 8.0
        elif late_med > early_ref * 1.4 and late_med > 20.0:
            trend = "slower"
            trend_bonus = -10.0

    score = round(_clamp(speed_score + rel_bonus + trend_bonus), 1)
    return score, {
        "median_reply_minutes": round(med, 1),
        "your_median_reply_minutes": round(your_med, 1) if your_med is not None else None,
        "latency_ratio": round(latency_ratio, 2) if latency_ratio is not None else None,
        "latency_trend": trend,
    }


def _compute_warmth(friend_msgs: list[ChatMessage]) -> tuple[float, dict[str, object]]:
    """Measure Gottman-inspired general positivity/warmth vs dry cues."""
    if not friend_msgs:
        return 0.0, {
            "positive_cues": 0,
            "dry_or_negative_cues": 0,
            "emoji_messages": 0,
            "exclamation_messages": 0,
            "positivity_ratio": 0.0,
        }

    pos_hits = 0
    neg_hits = 0
    emoji_msgs = 0
    excl_msgs = 0
    for msg in friend_msgs:
        tokens = _tokenize(msg.message)
        for idx, tok in enumerate(tokens):
            if tok in _POSITIVE_CUES:
                window = tokens[max(0, idx - 3) : idx]
                if not any(w in _NEGATION_WORDS for w in window):
                    pos_hits += 1
            if tok in _NEGATIVE_OR_DRY_CUES:
                neg_hits += 1
        if _has_emoji(msg.message, _ALL_WARM_EMOJIS):
            emoji_msgs += 1
        if "!" in msg.message:
            excl_msgs += 1

    warm_total = pos_hits + emoji_msgs + (0.5 * excl_msgs)
    ratio = (warm_total + 1.0) / (neg_hits + 1.0)
    ratio_score = _clamp((ratio / 5.0) * 100.0)
    density = warm_total / (len(friend_msgs) + 4.0)
    density_score = _clamp((density / 0.6) * 100.0)
    score = _clamp(0.65 * ratio_score + 0.35 * density_score)
    return round(score, 1), {
        "positive_cues": pos_hits,
        "dry_or_negative_cues": neg_hits,
        "emoji_messages": emoji_msgs,
        "exclamation_messages": excl_msgs,
        "positivity_ratio": round(ratio, 2),
    }


def _turn_has_romantic_signal(text: str) -> bool:
    norm = _normalize_text(text)
    return (
        _count_phrase_hits(norm, _DYADIC_PATTERNS, check_negation=True) > 0
        or _count_phrase_hits(norm, _ESCALATION_PATTERNS, check_negation=True) > 0
        or _count_phrase_hits(norm, _DISCLOSURE_PATTERNS) > 0
        or _has_emoji(text, _ROMANTIC_EMOJIS)
    )


def _compute_romantic_differentiation(
    messages: list[ChatMessage], your_name: str, friend_name: str
) -> tuple[float, float, float, float, float, dict[str, object]]:
    """Measure romantic escalation above platonic friendliness (Hall, Altman & Taylor, Walther)."""
    friend_msgs = [m for m in messages if m.sender == friend_name]
    if not friend_msgs:
        return 0.0, 0.0, 0.0, 0.0, 0.0, {
            "dyadic_cues": 0,
            "platonic_boundary_cues": 0,
            "disclosure_cues": 0,
            "late_night_or_morning_msgs": 0,
            "synchronous_bursts": 0,
            "romantic_emoji_messages": 0,
            "escalation_phrases": 0,
            "unprompted_romantic_turns": 0,
            "mirrored_romantic_turns": 0,
        }

    turns = _group_turns(messages, your_name, friend_name)
    dyadic_hits = 0
    weighted_dyadic = 0.0
    platonic_hits = 0
    disclosure_hits = 0
    weighted_disclosure = 0.0
    late_or_morning = 0
    romantic_emoji_msgs = 0
    escalation_hits = 0
    weighted_affinity_cues = 0.0
    unprompted_romantic_turns = 0
    mirrored_romantic_turns = 0

    for msg in friend_msgs:
        hour = msg.timestamp.hour
        if hour >= 22 or hour < 2 or (5 <= hour < 8):
            late_or_morning += 1
        if _has_emoji(msg.message, _ROMANTIC_EMOJIS):
            romantic_emoji_msgs += 1

    for idx, turn in enumerate(turns):
        if turn.sender != friend_name:
            continue
        prev_turn = turns[idx - 1] if idx > 0 else None
        prev_is_recent_you = (
            prev_turn is not None
            and prev_turn.sender == your_name
            and 0 <= (turn.start_ts - prev_turn.end_ts).total_seconds() < _SESSION_GAP_SECONDS
        )
        mirrored = prev_is_recent_you and _turn_has_romantic_signal(prev_turn.text)
        weight = 0.85 if mirrored else 1.2

        normalized = _normalize_text(turn.text)
        tokens = _tokenize(turn.text)
        t_dyadic = _count_phrase_hits(normalized, _DYADIC_PATTERNS, check_negation=True)
        t_platonic = sum(1 for t in tokens if t in _PLATONIC_MARKERS) + _count_phrase_hits(
            normalized, _GROUP_PATTERNS
        )
        t_disclosure = _count_phrase_hits(normalized, _DISCLOSURE_PATTERNS)
        t_escalation = _count_phrase_hits(normalized, _ESCALATION_PATTERNS, check_negation=True)
        t_rom_emoji = 1 if _has_emoji(turn.text, _ROMANTIC_EMOJIS) else 0

        dyadic_hits += t_dyadic
        weighted_dyadic += t_dyadic * weight
        platonic_hits += t_platonic
        disclosure_hits += t_disclosure
        weighted_disclosure += t_disclosure * weight
        escalation_hits += t_escalation
        weighted_affinity_cues += (t_rom_emoji * 1.2 + t_escalation * 1.5) * weight

        if t_dyadic + t_disclosure + t_escalation + t_rom_emoji > 0:
            if mirrored:
                mirrored_romantic_turns += 1
            else:
                unprompted_romantic_turns += 1

    n = len(friend_msgs)
    smoothed_n = n + _PRIOR_SMOOTHING
    # 1. Dyadic vs Platonic framing (0-100)
    dyadic_rate = weighted_dyadic / smoothed_n
    platonic_rate = platonic_hits / (n + 2.0)
    dyadic_score = round(_clamp(35.0 + dyadic_rate * 260.0 - platonic_rate * 220.0), 1)

    # 2. Self-Disclosure Depth (0-100) - Altman & Taylor (1973)
    disclosure_rate = weighted_disclosure / smoothed_n
    disclosure_score = round(_clamp(20.0 + disclosure_rate * 320.0), 1)

    # 3. Chronemic Rituals & Synchronous Presence (0-100) - Walther (1996)
    pair_msgs = [m for m in messages if m.sender in (your_name, friend_name)]
    bursts = 0
    run = 0
    for idx in range(1, len(pair_msgs)):
        gap = (pair_msgs[idx].timestamp - pair_msgs[idx - 1].timestamp).total_seconds()
        if pair_msgs[idx].sender != pair_msgs[idx - 1].sender and 0 <= gap <= 180:
            run += 1
            if run == 3:
                bursts += 1
        elif gap > 300 or gap < 0:
            run = 0

    ritual_rate = late_or_morning / smoothed_n
    chronemic_score = round(_clamp(15.0 + ritual_rate * 180.0 + min(45.0, bursts * 15.0)), 1)

    # 4. High-Affinity & Escalation Cues (0-100) - Hall (2010/2013)
    affinity_rate = weighted_affinity_cues / smoothed_n
    affinity_score = round(_clamp(10.0 + affinity_rate * 250.0 - platonic_rate * 150.0), 1)

    romantic_signal_score = round(
        0.30 * dyadic_score
        + 0.25 * disclosure_score
        + 0.25 * chronemic_score
        + 0.20 * affinity_score,
        1,
    )

    return romantic_signal_score, dyadic_score, disclosure_score, chronemic_score, affinity_score, {
        "dyadic_cues": dyadic_hits,
        "platonic_boundary_cues": platonic_hits,
        "disclosure_cues": disclosure_hits,
        "late_night_or_morning_msgs": late_or_morning,
        "synchronous_bursts": bursts,
        "romantic_emoji_messages": romantic_emoji_msgs,
        "escalation_phrases": escalation_hits,
        "unprompted_romantic_turns": unprompted_romantic_turns,
        "mirrored_romantic_turns": mirrored_romantic_turns,
    }


def _compute_momentum(
    messages: list[ChatMessage], your_name: str, friend_name: str
) -> tuple[str, float]:
    """Compare recent 35% of conversation against earlier 65% to detect trajectory."""
    pair_msgs = [m for m in messages if m.sender in (your_name, friend_name)]
    active_days = len({m.timestamp.date() for m in pair_msgs})
    if len(pair_msgs) < 12 or active_days < 2:
        return "insufficient_data", 0.0

    split = max(4, int(len(pair_msgs) * 0.65))
    earlier = pair_msgs[:split]
    recent = pair_msgs[split:]
    e_friend = [m for m in earlier if m.sender == friend_name]
    r_friend = [m for m in recent if m.sender == friend_name]
    if not e_friend or not r_friend:
        return "insufficient_data", 0.0

    e_warmth, _ = _compute_warmth(e_friend)
    r_warmth, _ = _compute_warmth(r_friend)
    e_rec, _ = _compute_reciprocity(earlier, your_name, friend_name)
    r_rec, _ = _compute_reciprocity(recent, your_name, friend_name)
    e_rom, *_ = _compute_romantic_differentiation(earlier, your_name, friend_name)
    r_rom, *_ = _compute_romantic_differentiation(recent, your_name, friend_name)

    delta = round(0.4 * (r_warmth - e_warmth) + 0.4 * (r_rom - e_rom) + 0.2 * (r_rec - e_rec), 1)
    if delta >= 8.0:
        return "heating_up", delta
    if delta <= -8.0:
        return "cooling_off", delta
    return "steady", delta


def _build_flags(
    lsm: float,
    rec_details: dict[str, object],
    bid_details: dict[str, object],
    lat_details: dict[str, object],
    rom_details: dict[str, object],
    rapport_score: float,
    romantic_score: float,
    momentum: str = "insufficient_data",
) -> tuple[list[str], list[str]]:
    green: list[str] = []
    caution: list[str] = []

    if lsm >= 75:
        green.append("SYNCED BRAINCELLS: High Language Style Matching — you literally talk like the same person (Ireland & Pennebaker, 2011)")
    if float(rec_details.get("friend_initiation_share", 0)) >= 0.38:
        green.append("UNPROMPTED PING DETECTED: They actually text first without you begging for crumbs")
    elif float(rec_details.get("friend_initiation_share", 0)) < 0.25 and (
        int(rec_details.get("your_initiations", 0)) + int(rec_details.get("friend_initiations", 0)) >= 3
    ):
        caution.append("ONE-SIDED OPS: You initiate >75% of chats. Agent, please put the phone down")

    if float(rec_details.get("friend_one_word_rate", 0)) >= 0.35:
        caution.append("SAHARA-LEVEL DRYNESS: High rate of 1-word replies ('k', 'ok', 'busy'). You are fighting for your life")
    elif float(rec_details.get("word_ratio", 0)) >= 0.85:
        green.append("PARAGRAPH RECIPROCITY: Matched word volume — not leaving you to carry the convo like Atlas")

    if float(bid_details.get("bid_turn_toward_rate", 0)) >= 0.75:
        green.append("BIDS ACCEPTED: Consistently turns toward your questions instead of ghosting the plot (Gottman, 1999)")
    elif float(bid_details.get("friend_question_rate", 0)) < 0.08:
        caution.append("ZERO CURIOSITY INTEL: Rarely asks questions back. You are conducting an unpaid podcast interview")

    med = lat_details.get("median_reply_minutes")
    if med is not None and float(med) <= 15.0:
        green.append(f"FAST RESPONSE INTERCEPT: Median reply time is {med} min (they are NOT ignoring your notifications)")
    if lat_details.get("latency_trend") == "faster":
        green.append("VELOCITY INCREASING: Reply speed is getting faster over time — stocks are UP")
    elif lat_details.get("latency_trend") == "slower":
        caution.append("SIGNAL DEGRADATION: Reply speed has slowed down noticeably. Prepare emotional bunker")

    if int(rom_details.get("dyadic_cues", 0)) >= 1:
        green.append("EXCLUSIVE DYADIC COMMS: Drops 'with you' / 'just us' / 'miss you' — main character behavior")
    if int(rom_details.get("disclosure_cues", 0)) >= 1:
        green.append("EMOTIONAL VAULT UNLOCKED: Real vulnerability & self-disclosure detected (Altman & Taylor, 1973)")
    if int(rom_details.get("escalation_phrases", 0)) >= 1 or int(rom_details.get("romantic_emoji_messages", 0)) >= 1:
        green.append("RIZZ ESCALATION CONFIRMED: 1-on-1 hangout cues or high-affinity romantic emojis in the logs")
    if int(rom_details.get("unprompted_romantic_turns", 0)) >= 2:
        green.append("UNPROMPTED RIZZ DEPLOYMENT: They initiate romantic/personal cues on their own (not just polite mirroring)")
    if momentum == "heating_up":
        green.append("TRAJECTORY HEATING UP: Recent messages are warmer & bolder than earlier logs — we are SO back")

    if int(rom_details.get("platonic_boundary_cues", 0)) >= 1:
        caution.append("BRO-ZONE HAZARD: Platonic/group words detected ('bro', 'dude', 'you guys', 'everyone'). Lethal if unchecked")
    if momentum == "cooling_off":
        caution.append("MOMENTUM COOLING OFF: Recent energy dropped hard compared to earlier logs — check if you got soft-ghosted")
    if rapport_score >= 62 and romantic_score < 45:
        caution.append(
            "DELULU CONTAINMENT WARNING: Friendliness ≠ romantic interest — elite vibes, zero romantic escalation (Hall, 2010)"
        )

    return green, caution


def analyze_rapport(
    messages: list[ChatMessage], your_name: str, friend_name: str
) -> RapportReport:
    """Compute a two-axis psychological rapport & romantic differentiation report."""
    your_msgs = [m for m in messages if m.sender == your_name]
    friend_msgs = [m for m in messages if m.sender == friend_name]
    pair_msgs = [m for m in messages if m.sender in (your_name, friend_name)]
    pair_count = len(pair_msgs)
    active_days = len({m.timestamp.date() for m in pair_msgs})

    lsm = compute_lsm(your_msgs, friend_msgs)
    reciprocity, rec_details = _compute_reciprocity(messages, your_name, friend_name)
    bids, bid_details = _compute_bids(messages, your_name, friend_name)
    latency, lat_details = _compute_latency(messages, your_name, friend_name)
    warmth, warm_details = _compute_warmth(friend_msgs)

    overall = round(
        0.25 * lsm + 0.25 * reciprocity + 0.20 * bids + 0.15 * latency + 0.15 * warmth,
        1,
    )

    (
        romantic_signal_score,
        dyadic_score,
        disclosure_score,
        chronemic_score,
        affinity_score,
        rom_details,
    ) = _compute_romantic_differentiation(messages, your_name, friend_name)

    momentum, momentum_delta = _compute_momentum(messages, your_name, friend_name)
    if momentum == "heating_up":
        romantic_signal_score = round(_clamp(romantic_signal_score + 4.0), 1)
    elif momentum == "cooling_off":
        romantic_signal_score = round(_clamp(romantic_signal_score - 5.0), 1)

    total_sessions = int(rec_details.get("your_initiations", 0)) + int(
        rec_details.get("friend_initiations", 0)
    )
    if pair_count >= 80 and active_days >= 7 and total_sessions >= 4:
        confidence = "high"
    elif pair_count >= 20 and active_days >= 3:
        confidence = "medium"
    else:
        confidence = "low"

    green_flags, caution_flags = _build_flags(
        lsm,
        rec_details,
        bid_details,
        lat_details,
        rom_details,
        overall,
        romantic_signal_score,
        momentum=momentum,
    )

    if overall >= 65 and romantic_signal_score >= 60 and len(caution_flags) <= 1 and momentum != "cooling_off":
        verdict = "NOT DELULU — MUTUAL RIZZ & ROMANTIC ESCALATION CONFIRMED"
        confession_readiness = "Green Light — Authorized to Confess (Do Not Fumble)"
        interpretation = (
            "DECLASSIFIED ASSESSMENT: Both general rapport (LSM, reciprocity, bids) and romantic escalation "
            "(dyadic framing, vulnerability, high-affinity cues) are legitimately high. You are not hallucinating. "
            "Deploy a 1-on-1 hangout or shoot your shot before you overthink it into oblivion."
        )
    elif overall >= 62 and romantic_signal_score < 45:
        verdict = "ELITE HOMIE VIBES, ZERO ROMANTIC ESCALATION"
        confession_readiness = "Platonic Zone Warning — Friendliness ≠ Romantic Interest"
        interpretation = (
            "DEFCON 3 CONTAINMENT: Per Jeffrey Hall's flirting science & Walther's Hyperpersonal Model, "
            "fast replies and warm memes often just mean you're a top-tier bestie. Do NOT drop a 4-paragraph "
            "confession yet—test the waters with an unambiguous 1-on-1 invite first."
        )
    elif overall >= 52 and romantic_signal_score >= 45:
        verdict = (
            "STRONG ARCHIVES, BUT RECENT SIGNAL IS COOLING OFF"
            if momentum == "cooling_off"
            else "SITUATIONSHIP LIMBO — PROMISING RIZZ DETECTED"
        )
        confession_readiness = (
            "Warm — Momentum Cooling Off; Proceed with Tactical Caution"
            if momentum == "cooling_off"
            else "Warm — Deploy a Low-Pressure 1-on-1 Invite First"
        )
        interpretation = (
            "FIELD NOTE: Real sparks exist in the intercept logs, but either consistency or romantic escalation "
            "isn't locked in yet. Stop analyzing 3-month-old emojis at 2 AM and test it with a real 1-on-1 hangout."
        )
    else:
        verdict = "CRITICAL DELULU ALERT — YOU ARE COOKED"
        confession_readiness = "Hold Off — Abort Mission & Touch Grass Immediately"
        interpretation = (
            "CLASSIFIED ROAST: Conversational effort or romantic differentiation is painfully low (dry replies, "
            "zero follow-up questions, or you carrying 90% of the initiations). Stand down, close WhatsApp, "
            "hydrate, and protect your dignity."
        )

    return RapportReport(
        overall_score=overall,
        romantic_signal_score=romantic_signal_score,
        confidence=confidence,
        verdict=verdict,
        confession_readiness=confession_readiness,
        interpretation=interpretation,
        lsm_score=lsm,
        reciprocity_score=reciprocity,
        bids_score=bids,
        latency_score=latency,
        warmth_score=warmth,
        dyadic_score=dyadic_score,
        disclosure_score=disclosure_score,
        chronemic_score=chronemic_score,
        affinity_score=affinity_score,
        green_flags=green_flags,
        caution_flags=caution_flags,
        citations=CITATIONS,
        details={
            **rec_details,
            **bid_details,
            **lat_details,
            **warm_details,
            **rom_details,
            "messages_analyzed": pair_count,
            "active_days": active_days,
            "momentum": momentum,
            "momentum_delta": momentum_delta,
        },
    )

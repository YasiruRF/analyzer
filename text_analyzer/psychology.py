from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from statistics import median

from text_analyzer.parser import ChatMessage
from text_analyzer.stats import compute_response_times

_WORD_RE = re.compile(r"[a-z']+")

# Pennebaker LIWC-inspired function-word categories for Linguistic Style Matching (LSM)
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

_ROMANTIC_AND_MEETUP_PHRASES = (
    "hang out", "grab coffee", "get coffee", "go out", "with you", "see you",
    "miss you", "next week", "this weekend", "free tonight", "free tomorrow",
    "count me in", "would love", "i'd love", "let's meet", "lets meet", "dinner",
    "facetime", "call me", "goodnight", "sweet dreams", "cant wait", "can't wait",
)

_NEGATIVE_OR_DRY_CUES = {
    "k", "kk", "ok", "okay", "meh", "nah", "nope", "busy", "later", "whatever",
    "idk", "fine", "bye", "stop", "annoying", "tired", "cant", "can't", "won't",
    "sorry", "ugh", "bad", "hate", "boring",
}

_WARM_EMOJI_CHARS = set("😊😁😄😂🤣😍🥰😘❤️💕💖💗💓💘✨🙌🎉👍🥳😌🤗😉🥺👉👈")
_SESSION_GAP_SECONDS = 4 * 3600


@dataclass(frozen=True)
class RapportReport:
    overall_score: float
    confidence: str
    verdict: str
    confession_readiness: str
    interpretation: str
    lsm_score: float
    reciprocity_score: float
    bids_score: float
    latency_score: float
    warmth_score: float
    green_flags: list[str]
    caution_flags: list[str]
    details: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def compute_lsm(your_msgs: list[ChatMessage], friend_msgs: list[ChatMessage]) -> float:
    """Compute Pennebaker Linguistic Style Matching (0-100) across function-word categories."""
    your_tokens = [tok for m in your_msgs for tok in _tokenize(m.message)]
    friend_tokens = [tok for m in friend_msgs for tok in _tokenize(m.message)]
    if not your_tokens or not friend_tokens:
        return 50.0

    category_scores: list[float] = []
    for words in _FUNCTION_CATEGORIES.values():
        p_you = sum(1 for t in your_tokens if t in words) / len(your_tokens)
        p_friend = sum(1 for t in friend_tokens if t in words) / len(friend_tokens)
        denom = p_you + p_friend + 0.0001
        lsm_cat = 1.0 - (abs(p_you - p_friend) / denom)
        category_scores.append(max(0.0, lsm_cat))

    return round((sum(category_scores) / len(category_scores)) * 100.0, 1)


def _compute_reciprocity(
    messages: list[ChatMessage], your_name: str, friend_name: str
) -> tuple[float, dict[str, object]]:
    """Evaluate initiation balance (after >=4h gaps) and word-volume balance."""
    your_msgs = [m for m in messages if m.sender == your_name]
    friend_msgs = [m for m in messages if m.sender == friend_name]
    if not your_msgs or not friend_msgs:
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
    for msg in messages:
        if prev_ts is None or (msg.timestamp - prev_ts).total_seconds() >= _SESSION_GAP_SECONDS:
            if msg.sender == your_name:
                your_init += 1
            elif msg.sender == friend_name:
                friend_init += 1
        prev_ts = msg.timestamp

    total_init = your_init + friend_init
    friend_init_share = (friend_init / total_init) if total_init > 0 else 0.5
    init_score = _clamp(100.0 - abs(friend_init_share - 0.5) * 160.0)

    your_avg_words = sum(len(_tokenize(m.message)) for m in your_msgs) / len(your_msgs)
    friend_avg_words = sum(len(_tokenize(m.message)) for m in friend_msgs) / len(friend_msgs)
    word_ratio = (friend_avg_words / your_avg_words) if your_avg_words > 0 else 1.0
    volume_score = (
        _clamp(min(word_ratio, 1.2) * 100.0)
        if word_ratio < 1.0
        else _clamp(100.0 - (word_ratio - 1.0) * 25.0)
    )

    dry_rate = sum(1 for m in friend_msgs if len(_tokenize(m.message)) <= 1) / len(friend_msgs)
    dry_penalty = dry_rate * 35.0

    score = _clamp(0.45 * init_score + 0.55 * volume_score - dry_penalty)
    return round(score, 1), {
        "your_initiations": your_init,
        "friend_initiations": friend_init,
        "friend_initiation_share": round(friend_init_share, 2),
        "your_avg_words": round(your_avg_words, 1),
        "friend_avg_words": round(friend_avg_words, 1),
        "word_ratio": round(word_ratio, 2),
        "friend_one_word_rate": round(dry_rate, 2),
    }


def _compute_bids(
    messages: list[ChatMessage], your_name: str, friend_name: str
) -> tuple[float, dict[str, object]]:
    """Evaluate Gottman-style bids: question reciprocity and turning toward your questions."""
    friend_msgs = [m for m in messages if m.sender == friend_name]
    if not friend_msgs:
        return 0.0, {"friend_question_rate": 0.0, "your_bids_measured": 0, "bid_turn_toward_rate": 0.0}

    friend_questions = sum(1 for m in friend_msgs if "?" in m.message)
    friend_q_rate = friend_questions / len(friend_msgs)
    q_score = _clamp((friend_q_rate / 0.20) * 100.0)

    your_bids = 0
    turned_toward = 0
    for idx in range(len(messages) - 1):
        curr = messages[idx]
        nxt = messages[idx + 1]
        if curr.sender == your_name and "?" in curr.message and nxt.sender == friend_name:
            your_bids += 1
            if len(_tokenize(nxt.message)) >= 3 or "?" in nxt.message:
                turned_toward += 1

    turn_rate = (turned_toward / your_bids) if your_bids > 0 else 0.5
    turn_score = _clamp((turn_rate / 0.85) * 100.0)

    score = round(0.5 * q_score + 0.5 * turn_score, 1)
    return score, {
        "friend_question_rate": round(friend_q_rate, 2),
        "your_bids_measured": your_bids,
        "bid_turn_toward_rate": round(turn_rate, 2),
    }


def _compute_latency(
    messages: list[ChatMessage], your_name: str, friend_name: str
) -> tuple[float, dict[str, object]]:
    """Score median response latency and whether latency is improving or slowing down."""
    latencies = [x for x in compute_response_times(messages, your_name, friend_name) if x is not None]
    if not latencies:
        return 50.0, {"median_reply_minutes": None, "latency_trend": "insufficient_data"}

    med = float(median(latencies))
    if med <= 5.0:
        speed_score = 100.0
    elif med <= 30.0:
        speed_score = 100.0 - (med - 5.0) * 1.0
    elif med <= 180.0:
        speed_score = 75.0 - (med - 30.0) * 0.25
    else:
        speed_score = max(10.0, 37.5 - (med - 180.0) * 0.05)

    trend = "steady"
    trend_bonus = 0.0
    if len(latencies) >= 6:
        mid = len(latencies) // 2
        early_med = float(median(latencies[:mid]))
        late_med = float(median(latencies[mid:]))
        if late_med < early_med * 0.8:
            trend = "faster"
            trend_bonus = 8.0
        elif late_med > early_med * 1.4 and late_med > 20.0:
            trend = "slower"
            trend_bonus = -10.0

    score = round(_clamp(speed_score + trend_bonus), 1)
    return score, {
        "median_reply_minutes": round(med, 1),
        "latency_trend": trend,
    }


def _compute_warmth(friend_msgs: list[ChatMessage]) -> tuple[float, dict[str, object]]:
    """Measure Gottman-inspired positivity/warmth and romantic/meetup cues vs dry cues."""
    if not friend_msgs:
        return 0.0, {
            "positive_cues": 0,
            "meetup_or_warm_phrases": 0,
            "dry_or_negative_cues": 0,
            "emoji_messages": 0,
            "exclamation_messages": 0,
            "positivity_ratio": 0.0,
        }

    pos_hits = 0
    phrase_hits = 0
    neg_hits = 0
    emoji_msgs = 0
    excl_msgs = 0
    for msg in friend_msgs:
        lower_text = msg.message.lower()
        tokens = _tokenize(msg.message)
        pos_hits += sum(1 for t in tokens if t in _POSITIVE_CUES)
        phrase_hits += sum(1 for phrase in _ROMANTIC_AND_MEETUP_PHRASES if phrase in lower_text)
        neg_hits += sum(1 for t in tokens if t in _NEGATIVE_OR_DRY_CUES)
        if any(ch in _WARM_EMOJI_CHARS for ch in msg.message):
            emoji_msgs += 1
        if "!" in msg.message:
            excl_msgs += 1

    warm_total = pos_hits + (phrase_hits * 1.5) + emoji_msgs + (0.5 * excl_msgs)
    ratio = (warm_total + 1.0) / (neg_hits + 1.0)
    score = _clamp((ratio / 5.0) * 90.0 + min(10.0, (emoji_msgs / len(friend_msgs)) * 40.0))
    return round(score, 1), {
        "positive_cues": pos_hits,
        "meetup_or_warm_phrases": phrase_hits,
        "dry_or_negative_cues": neg_hits,
        "emoji_messages": emoji_msgs,
        "exclamation_messages": excl_msgs,
        "positivity_ratio": round(ratio, 2),
    }


def _build_flags(
    lsm: float,
    rec_details: dict[str, object],
    bid_details: dict[str, object],
    lat_details: dict[str, object],
    warm_details: dict[str, object],
) -> tuple[list[str], list[str]]:
    green: list[str] = []
    caution: list[str] = []

    if lsm >= 75:
        green.append("Strong unconscious linguistic style matching (high psychological rapport)")
    if float(rec_details.get("friend_initiation_share", 0)) >= 0.38:
        green.append("They regularly initiate conversations on their own")
    elif float(rec_details.get("friend_initiation_share", 0)) < 0.25 and (
        int(rec_details.get("your_initiations", 0)) + int(rec_details.get("friend_initiations", 0)) >= 3
    ):
        caution.append("You initiate most conversations (<25% initiated by them)")

    if float(rec_details.get("friend_one_word_rate", 0)) >= 0.35:
        caution.append("High rate of 1-word / dry replies")
    elif float(rec_details.get("word_ratio", 0)) >= 0.85:
        green.append("Balanced message length and conversational investment")

    if float(bid_details.get("bid_turn_toward_rate", 0)) >= 0.75:
        green.append("Consistently turns toward your questions with thoughtful replies")
    elif float(bid_details.get("friend_question_rate", 0)) < 0.08:
        caution.append("Rarely asks questions back to keep the conversation going")

    med = lat_details.get("median_reply_minutes")
    if med is not None and float(med) <= 15.0:
        green.append(f"Fast median reply time ({med} min)")
    if lat_details.get("latency_trend") == "faster":
        green.append("Reply speed has gotten faster over time")
    elif lat_details.get("latency_trend") == "slower":
        caution.append("Reply latency has slowed down noticeably over time")

    if int(warm_details.get("meetup_or_warm_phrases", 0)) >= 1:
        green.append("Uses warm, affectionate, or future-meetup language")
    if int(warm_details.get("emoji_messages", 0)) >= 1 and float(warm_details.get("positivity_ratio", 0)) >= 3.0:
        green.append("High warmth & positivity ratio (Gottman 5:1+ range)")

    return green, caution


def analyze_rapport(
    messages: list[ChatMessage], your_name: str, friend_name: str
) -> RapportReport:
    """Compute a multi-dimensional psychological rapport & romantic compatibility report."""
    your_msgs = [m for m in messages if m.sender == your_name]
    friend_msgs = [m for m in messages if m.sender == friend_name]
    pair_count = len(your_msgs) + len(friend_msgs)

    lsm = compute_lsm(your_msgs, friend_msgs)
    reciprocity, rec_details = _compute_reciprocity(messages, your_name, friend_name)
    bids, bid_details = _compute_bids(messages, your_name, friend_name)
    latency, lat_details = _compute_latency(messages, your_name, friend_name)
    warmth, warm_details = _compute_warmth(friend_msgs)

    overall = round(
        0.25 * lsm + 0.25 * reciprocity + 0.20 * bids + 0.15 * latency + 0.15 * warmth,
        1,
    )

    if pair_count < 20:
        confidence = "low"
    elif pair_count < 80:
        confidence = "medium"
    else:
        confidence = "high"

    green_flags, caution_flags = _build_flags(lsm, rec_details, bid_details, lat_details, warm_details)

    if overall >= 74 and len(caution_flags) <= 1:
        verdict = "Strong mutual interest & romantic rapport"
        confession_readiness = "Green Light — Strong Mutual Signals"
        interpretation = (
            "High linguistic matching, balanced initiation, active bid-turning, and warm language "
            "align with strong mutual interest. Good moment to suggest a 1-on-1 hangout or be direct."
        )
    elif overall >= 58:
        verdict = "Warm & promising, with room to build momentum"
        confession_readiness = "Warm — Test with a 1-on-1 Invite First"
        interpretation = (
            "Positive engagement is there, though some dimensions (initiation, question reciprocity, "
            "or warmth) are moderate. Suggest a low-pressure 1-on-1 meetup before a big confession."
        )
    elif overall >= 42:
        verdict = "Mixed / friendly or asymmetric signals"
        confession_readiness = "Caution — Signals Look Mixed"
        interpretation = (
            "Polite or friendly engagement, but mutual investment and romantic/meetup cues are uneven. "
            "Check the caution flags below before confessing."
        )
    else:
        verdict = "Low reciprocity / one-sided investment"
        confession_readiness = "Hold Off — Low Reciprocity"
        interpretation = (
            "Conversation effort is heavily one-sided (short replies, low question reciprocity, or "
            "slowing response times). Holding off on a confession is recommended."
        )

    return RapportReport(
        overall_score=overall,
        confidence=confidence,
        verdict=verdict,
        confession_readiness=confession_readiness,
        interpretation=interpretation,
        lsm_score=lsm,
        reciprocity_score=reciprocity,
        bids_score=bids,
        latency_score=latency,
        warmth_score=warmth,
        green_flags=green_flags,
        caution_flags=caution_flags,
        details={
            **rec_details,
            **bid_details,
            **lat_details,
            **warm_details,
            "messages_analyzed": pair_count,
        },
    )

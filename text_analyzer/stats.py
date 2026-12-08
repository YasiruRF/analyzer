from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from text_analyzer.parser import ChatMessage


@dataclass(frozen=True)
class DailyStats:
    day: date
    your_messages: int
    friend_messages: int
    total_messages: int
    response_rate: float | None
    friend_avg_words: float | None


def _is_overnight_sleep_gap(start_ts, end_ts, delta_min: float) -> bool:
    """Return True if a reply gap spans overnight sleep (late night -> next morning)."""
    return (
        delta_min > 360.0
        and (start_ts.hour >= 22 or start_ts.hour < 6)
        and end_ts.date() > start_ts.date()
    )


def compute_response_times(
    messages: list[ChatMessage], your_name: str, friend_name: str
) -> list[float | None]:
    """Compute reply latency in minutes when friend_name replies to your_name's turn.

    Ignores intervening third-party messages in group chats, negative timestamp
    deltas, overnight sleep gaps, and multi-day (>24h) new-session gaps.
    """
    latencies: list[float | None] = [None] * len(messages)
    pending_your_ts = None

    for idx, curr_msg in enumerate(messages):
        if curr_msg.sender == your_name:
            if pending_your_ts is None:
                pending_your_ts = curr_msg.timestamp
        elif curr_msg.sender == friend_name and pending_your_ts is not None:
            delta_min = (curr_msg.timestamp - pending_your_ts).total_seconds() / 60.0
            if (
                0.0 <= delta_min <= 1440.0
                and not _is_overnight_sleep_gap(pending_your_ts, curr_msg.timestamp, delta_min)
            ):
                latencies[idx] = delta_min
            pending_your_ts = None
    return latencies


def compute_daily_stats(
    messages: list[ChatMessage], your_name: str, friend_name: str
) -> list[DailyStats]:
    """Aggregate per-day message counts, zero-safe response rate, and avg word counts."""
    if not messages:
        return []

    by_day: dict[date, list[ChatMessage]] = defaultdict(list)
    for msg in messages:
        by_day[msg.timestamp.date()].append(msg)

    stats: list[DailyStats] = []
    for day in sorted(by_day):
        day_msgs = by_day[day]
        yours = sum(1 for m in day_msgs if m.sender == your_name)
        friend_msgs = [m for m in day_msgs if m.sender == friend_name]
        friends = len(friend_msgs)
        response_rate = (friends / yours) if yours > 0 else None
        friend_avg_words = (
            sum(len(m.message.split()) for m in friend_msgs) / friends
            if friends > 0
            else None
        )
        stats.append(
            DailyStats(
                day=day,
                your_messages=yours,
                friend_messages=friends,
                total_messages=len(day_msgs),
                response_rate=response_rate,
                friend_avg_words=friend_avg_words,
            )
        )
    return stats


def summarize_chat(
    messages: list[ChatMessage], your_name: str, friend_name: str
) -> dict[str, object]:
    """Return high-level summary metrics for a parsed conversation."""
    latencies = [x for x in compute_response_times(messages, your_name, friend_name) if x is not None]
    yours = sum(1 for m in messages if m.sender == your_name)
    friends = sum(1 for m in messages if m.sender == friend_name)
    return {
        "total_messages": len(messages),
        "your_messages": yours,
        "friend_messages": friends,
        "avg_response_minutes": (sum(latencies) / len(latencies)) if latencies else None,
    }

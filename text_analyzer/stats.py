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


def compute_response_times(
    messages: list[ChatMessage], your_name: str, friend_name: str
) -> list[float | None]:
    """Compute reply latency in minutes when friend_name replies to your_name."""
    latencies: list[float | None] = [None] * len(messages)
    for idx in range(1, len(messages)):
        prev_msg = messages[idx - 1]
        curr_msg = messages[idx]
        if prev_msg.sender == your_name and curr_msg.sender == friend_name:
            delta_min = (curr_msg.timestamp - prev_msg.timestamp).total_seconds() / 60.0
            latencies[idx] = max(0.0, delta_min)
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

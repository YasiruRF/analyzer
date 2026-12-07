from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from text_analyzer.cli import main
from text_analyzer.parser import ChatMessage, parse_chat_lines
from text_analyzer.sentiment import SentimentRow, predict_outcome
from text_analyzer.stats import compute_daily_stats, compute_response_times, summarize_chat
from text_analyzer.visualizer import plot_daily_trends


def test_parse_chat_lines_supports_multiple_formats_and_multiline():
    lines = [
        "3/8/24, 12:08 - Alice: Hey there!\n",
        "How is your day going?\n",
        "03/08/2024, 12:15 PM - Bob: <Media omitted>\n",
        "[3/8/24, 12:20 PM] Bob: Doing great, thanks!\n",
        "3/8/24, 12:25 - Alice: null\n",
    ]
    msgs = parse_chat_lines(lines)
    assert len(msgs) == 2
    assert msgs[0].sender == "Alice"
    assert msgs[0].message == "Hey there!\nHow is your day going?"
    assert msgs[1].sender == "Bob"
    assert msgs[1].timestamp == datetime(2024, 3, 8, 12, 20)


def test_stats_and_zero_division_safety():
    msgs = [
        ChatMessage(datetime(2024, 3, 8, 10, 0), "Alice", "Hello"),
        ChatMessage(datetime(2024, 3, 8, 10, 15), "Bob", "Hi Alice"),
        ChatMessage(datetime(2024, 3, 9, 9, 0), "Bob", "Good morning"),
    ]
    latencies = compute_response_times(msgs, "Alice", "Bob")
    assert latencies == [None, 15.0, None]

    daily = compute_daily_stats(msgs, "Alice", "Bob")
    assert len(daily) == 2
    assert daily[0].response_rate == 1.0
    assert daily[0].friend_avg_words == 2.0
    assert daily[1].your_messages == 0
    assert daily[1].response_rate is None

    summary = summarize_chat(msgs, "Alice", "Bob")
    assert summary["total_messages"] == 3
    assert summary["avg_response_minutes"] == 15.0


def test_predict_outcome_uses_explicit_friend_baseline():
    rows = [
        SentimentRow(ChatMessage(datetime(2024, 3, 8, 10, 0), "Bob", "great"), 0.5, 0.8, 0.0, 0.2, 0.7, 1),
    ]
    assert "positive" in predict_outcome(rows, "Bob", "awesome", polarity_fn=lambda _: 0.8)
    assert "negative" in predict_outcome(rows, "Bob", "bad", polarity_fn=lambda _: -0.2)
    assert "uncertain" in predict_outcome(rows, "Bob", "ok", polarity_fn=lambda _: 0.52)


def test_cli_end_to_end_with_plots(tmp_path: Path):
    chat_file = tmp_path / "sample_chat.txt"
    chat_file.write_text(
        "3/8/24, 10:00 - Alice: Morning!\n"
        "3/8/24, 10:05 - Bob: Hey! Ready for coffee?\n",
        encoding="utf-8",
    )
    plots_dir = tmp_path / "plots"
    rc = main([str(chat_file), "--you", "Alice", "--friend", "Bob", "--save-plots", str(plots_dir)])
    assert rc == 0
    assert (plots_dir / "daily_trends.png").is_file()
    assert plot_daily_trends([], "Alice", "Bob") is None

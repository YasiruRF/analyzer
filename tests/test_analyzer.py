from datetime import datetime
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import urllib.request

import matplotlib

matplotlib.use("Agg")

from text_analyzer.cli import main
from text_analyzer.parser import ChatMessage, parse_chat_lines
from text_analyzer.psychology import analyze_rapport
from text_analyzer.sentiment import SentimentRow, predict_outcome
from text_analyzer.server import AnalyzerRequestHandler, analyze_payload, extract_participants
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


def test_psychology_rapport_distinguishes_romantic_vs_platonic_vs_dry():
    romantic = [
        ChatMessage(datetime(2024, 3, 1, 22, 30), "Alice", "Hey! How was your morning class?"),
        ChatMessage(datetime(2024, 3, 1, 22, 32), "Bob", "Honestly I feel like I only survived because of you 😊❤️ How was yours?"),
        ChatMessage(datetime(2024, 3, 1, 22, 34), "Bob", "Wish you were here, let's grab coffee just us this weekend?"),
        ChatMessage(datetime(2024, 3, 1, 22, 35), "Alice", "Yes! I would love to grab coffee with you!"),
        ChatMessage(datetime(2024, 3, 2, 7, 15), "Bob", "Good morning! Can't wait to see you later 😘"),
    ]
    platonic = [
        ChatMessage(datetime(2024, 3, 1, 13, 0), "Alice", "Hey! How was the lab today?"),
        ChatMessage(datetime(2024, 3, 1, 13, 5), "Bob", "Pretty good bro! How did your quiz go? 😂"),
        ChatMessage(datetime(2024, 3, 2, 14, 0), "Bob", "Dude are you guys coming to the study session?"),
        ChatMessage(datetime(2024, 3, 2, 14, 5), "Alice", "Yeah I think everyone is going at 3!"),
        ChatMessage(datetime(2024, 3, 3, 15, 0), "Bob", "Awesome thanks mate, see you guys there!"),
    ]
    dry = [
        ChatMessage(datetime(2024, 3, 1, 10, 0), "Alice", "Hey! How was your morning class today?"),
        ChatMessage(datetime(2024, 3, 1, 16, 30), "Bob", "ok"),
        ChatMessage(datetime(2024, 3, 2, 10, 0), "Alice", "Want to grab coffee sometime this week?"),
        ChatMessage(datetime(2024, 3, 2, 19, 0), "Bob", "busy"),
        ChatMessage(datetime(2024, 3, 3, 11, 0), "Alice", "Let me know when you are free!"),
        ChatMessage(datetime(2024, 3, 3, 22, 0), "Bob", "k"),
    ]
    r_rom = analyze_rapport(romantic, "Alice", "Bob")
    r_plat = analyze_rapport(platonic, "Alice", "Bob")
    r_dry = analyze_rapport(dry, "Alice", "Bob")

    assert r_rom.overall_score > r_dry.overall_score + 20.0
    assert r_rom.romantic_signal_score > r_plat.romantic_signal_score + 20.0
    assert "Platonic" in r_plat.confession_readiness or "Hold Off" in r_plat.confession_readiness
    assert "Green Light" in r_rom.confession_readiness or "Warm" in r_rom.confession_readiness
    assert "Hold Off" in r_dry.confession_readiness
    assert len(r_rom.citations) == 5


def test_predict_outcome_uses_explicit_friend_baseline():
    rows = [
        SentimentRow(ChatMessage(datetime(2024, 3, 8, 10, 0), "Bob", "great"), 0.5, 0.8, 0.0, 0.2, 0.7, 1),
    ]
    assert "positive" in predict_outcome(rows, "Bob", "awesome", polarity_fn=lambda _: 0.8)
    assert "negative" in predict_outcome(rows, "Bob", "bad", polarity_fn=lambda _: -0.2)
    assert "uncertain" in predict_outcome(rows, "Bob", "ok", polarity_fn=lambda _: 0.52)


def test_server_endpoints_and_payload():
    chat_text = (
        "3/8/24, 10:00 AM - Alice: Hey! Want to grab lunch?\n"
        "3/8/24, 10:03 AM - Bob: Yes! That sounds awesome, where should we go?\n"
    )
    participants = extract_participants(chat_text)
    assert len(participants) == 2
    payload = analyze_payload(chat_text, "Alice", "Bob")
    assert "rapport" in payload and payload["rapport"]["overall_score"] > 0

    server = ThreadingHTTPServer(("127.0.0.1", 0), AnalyzerRequestHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health") as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode())["status"] == "ok"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/analyze",
            data=json.dumps({"chat_text": chat_text, "your_name": "Alice", "friend_name": "Bob"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode())
            assert data["summary"]["total_messages"] == 2
    finally:
        server.shutdown()
        server.server_close()


def test_vercel_entrypoint_exports_handler():
    from api.index import handler

    assert issubclass(handler, AnalyzerRequestHandler)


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

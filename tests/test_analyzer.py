from datetime import datetime
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import urllib.error
import urllib.request

import matplotlib

matplotlib.use("Agg")

from text_analyzer.cli import main
from text_analyzer.parser import ChatMessage, parse_chat_lines
from text_analyzer.psychology import analyze_rapport, compute_lsm
from text_analyzer.sentiment import SentimentRow, predict_outcome
from text_analyzer.server import (
    MAX_BODY_BYTES,
    AnalyzerRequestHandler,
    analyze_payload,
    extract_participants,
)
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


def test_parse_chat_lines_infers_dmy_consistently():
    lines = [
        "12/03/24, 10:00 - Alice: First day\n",
        "13/03/24, 10:05 - Bob: Next day\n",
    ]
    msgs = parse_chat_lines(lines)
    assert len(msgs) == 2
    assert msgs[0].timestamp == datetime(2024, 3, 12, 10, 0)
    assert msgs[1].timestamp == datetime(2024, 3, 13, 10, 5)


def test_psychology_ignores_third_party_senders_in_group_chat():
    msgs = [
        ChatMessage(datetime(2024, 3, 1, 10, 0), "Alice", "Hey Bob, how are you?"),
        ChatMessage(datetime(2024, 3, 1, 10, 1), "Charlie", "Random chatter 1"),
        ChatMessage(datetime(2024, 3, 1, 10, 2), "Dave", "Random chatter 2"),
        ChatMessage(datetime(2024, 3, 1, 10, 3), "Charlie", "Random chatter 3"),
        ChatMessage(datetime(2024, 3, 1, 10, 4), "Dave", "Random chatter 4"),
        ChatMessage(datetime(2024, 3, 1, 10, 5), "Bob", "Doing great, thanks for asking!"),
    ]
    report = analyze_rapport(msgs, "Alice", "Bob")
    assert report.details["synchronous_bursts"] == 0
    assert report.details["your_bids_measured"] == 1
    assert report.details["bid_turn_toward_rate"] == 1.0


def test_server_security_headers_validation_and_query_strings():
    sample = (
        "3/8/24, 10:00 AM - Alice: Hey!\n"
        "3/8/24, 10:03 AM - Bob: Hi there!\n"
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), AnalyzerRequestHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Query string on root + HTML security headers
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/?ref=test") as resp:
            assert resp.status == 200
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert resp.headers.get("X-Frame-Options") == "DENY"
            assert resp.headers.get("Content-Security-Policy")
            assert "Python" not in (resp.headers.get("Server") or "")

        # Query string on API + Cache-Control: no-store
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health?t=1") as resp:
            assert resp.status == 200
            assert resp.headers.get("Cache-Control") == "no-store"

        # Non-object JSON body -> 400 (no crash)
        req_list = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/participants",
            data=b"[]",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req_list)
            raise AssertionError("Expected HTTPError 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400

        # Non-string chat_text -> 400
        req_null = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/participants",
            data=json.dumps({"chat_text": None}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req_null)
            raise AssertionError("Expected HTTPError 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400

        # Identical participants -> 400
        req_same = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/analyze",
            data=json.dumps({"chat_text": sample, "your_name": "Alice", "friend_name": "Alice"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req_same)
            raise AssertionError("Expected HTTPError 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400

        # Oversized Content-Length -> 413 without reading unbounded body
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.putrequest("POST", "/api/participants")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(MAX_BODY_BYTES + 1))
            conn.endheaders()
            resp = conn.getresponse()
            assert resp.status == 413
        finally:
            conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_parser_filters_deleted_edited_and_system_messages():
    lines = [
        "3/8/24, 10:00 - System: Messages and calls are end-to-end encrypted.\n",
        "3/8/24, 10:01 - Alice: This message was deleted\n",
        "3/8/24, 10:02 - Bob: You deleted this message\n",
        "3/8/24, 10:03 - Alice: Hello there <This message was edited>\n",
        "3/8/24, 10:04 - Bob: image omitted\n",
    ]
    msgs = parse_chat_lines(lines)
    assert len(msgs) == 1
    assert msgs[0].sender == "Alice"
    assert msgs[0].message == "Hello there"


def test_romantic_emoji_does_not_match_variation_selector_fe0f():
    non_romantic = [
        ChatMessage(datetime(2024, 3, 1, 10, 0), "Alice", "Flight info?"),
        ChatMessage(datetime(2024, 3, 1, 10, 2), "Bob", "Weather is ☀️ flight ✈️ warning ⚠️"),
    ]
    r_non = analyze_rapport(non_romantic, "Alice", "Bob")
    assert r_non.details["romantic_emoji_messages"] == 0

    with_heart = [
        ChatMessage(datetime(2024, 3, 1, 10, 0), "Alice", "Hey!"),
        ChatMessage(datetime(2024, 3, 1, 10, 2), "Bob", "Thank you ❤️"),
    ]
    r_heart = analyze_rapport(with_heart, "Alice", "Bob")
    assert r_heart.details["romantic_emoji_messages"] == 1


def test_word_boundaries_smart_quotes_and_negation():
    tricky = [
        ChatMessage(datetime(2024, 3, 1, 12, 0), "Alice", "Any news?"),
        ChatMessage(
            datetime(2024, 3, 1, 12, 2),
            "Bob",
            "Quick update on the steam engine, I distrust it. Definitely not a date and I don’t miss you.",
        ),
    ]
    r_tricky = analyze_rapport(tricky, "Alice", "Bob")
    assert r_tricky.details["escalation_phrases"] == 0
    assert r_tricky.details["platonic_boundary_cues"] == 0
    assert r_tricky.details["disclosure_cues"] == 0
    assert r_tricky.details["dyadic_cues"] == 0

    ios_quotes = [
        ChatMessage(datetime(2024, 3, 1, 12, 0), "Alice", "Coffee tomorrow?"),
        ChatMessage(datetime(2024, 3, 1, 12, 2), "Bob", "I’d love that, can’t wait!"),
    ]
    r_ios = analyze_rapport(ios_quotes, "Alice", "Bob")
    assert r_ios.details["escalation_phrases"] == 2


def test_lsm_ignores_unused_categories():
    # Neither speaker uses articles, prepositions, auxiliaries, conjunctions, or negations.
    # Only personal_pronouns differs (Alice uses "i", Bob uses zero function words).
    a = [ChatMessage(datetime(2024, 3, 1, 10, 0), "Alice", "i run")]
    b = [ChatMessage(datetime(2024, 3, 1, 10, 1), "Bob", "cats jump")]
    # Previously returned ~83.3 because 5 unused categories scored 1.0 each.
    assert compute_lsm(a, b) < 10.0


def test_turn_grouping_and_overnight_latency_exclusion():
    msgs = [
        # Alice double-texts a question + follow-up; Charlie interrupts; Bob double-texts reply
        ChatMessage(datetime(2024, 3, 1, 10, 0), "Alice", "How was your day?"),
        ChatMessage(datetime(2024, 3, 1, 10, 1), "Alice", "Also did you eat?"),
        ChatMessage(datetime(2024, 3, 1, 10, 2), "Charlie", "Hey everyone"),
        ChatMessage(datetime(2024, 3, 1, 10, 5), "Bob", "Good!"),
        ChatMessage(datetime(2024, 3, 1, 10, 6), "Bob", "Had pasta and hung out with friends"),
        # Overnight sleep gap: 23:30 -> 07:30 next morning (480 min) should be excluded
        ChatMessage(datetime(2024, 3, 1, 23, 30), "Alice", "Goodnight!"),
        ChatMessage(datetime(2024, 3, 2, 7, 30), "Bob", "ok"),
    ]
    latencies = compute_response_times(msgs, "Alice", "Bob")
    assert latencies[3] == 5.0
    assert latencies[6] is None

    report = analyze_rapport(msgs, "Alice", "Bob")
    assert report.details["your_bids_measured"] == 1
    assert report.details["bid_turn_toward_rate"] == 1.0
    # Bob's first turn ("Good!\nHad pasta...") is NOT dry; his second turn ("ok") IS dry
    assert report.details["friend_one_word_rate"] == 0.5


def test_bayesian_smoothing_prevents_small_sample_extremes():
    tiny = [
        ChatMessage(datetime(2024, 3, 1, 12, 0), "Alice", "Hey"),
        ChatMessage(datetime(2024, 3, 1, 12, 1), "Bob", "miss you"),
        ChatMessage(datetime(2024, 3, 1, 12, 2), "Bob", "ok"),
    ]
    r_tiny = analyze_rapport(tiny, "Alice", "Bob")
    assert r_tiny.dyadic_score < 95.0

    long_neutral = [ChatMessage(datetime(2024, 3, 1, 10, 0), "Alice", "update")] + [
        ChatMessage(datetime(2024, 3, 1, 10, 1), "Bob", "cool" if i < 4 else "noted")
        for i in range(60)
    ]
    r_long = analyze_rapport(long_neutral, "Alice", "Bob")
    assert r_long.warmth_score < 80.0


def test_emoji_only_and_direct_answers_not_penalized_as_dry():
    msgs = [
        ChatMessage(datetime(2024, 3, 1, 10, 0), "Alice", "Look at this photo!"),
        ChatMessage(datetime(2024, 3, 1, 10, 1), "Bob", "😍😍❤️"),
        ChatMessage(datetime(2024, 3, 1, 10, 2), "Alice", "What time works?"),
        ChatMessage(datetime(2024, 3, 1, 10, 3), "Bob", "7pm"),
    ]
    report = analyze_rapport(msgs, "Alice", "Bob")
    assert report.details["friend_one_word_rate"] == 0.0


def test_personal_questions_outscore_logistical_questions():
    personal = [
        ChatMessage(datetime(2024, 3, 1, 10, 0), "Alice", "Hey there"),
        ChatMessage(datetime(2024, 3, 1, 10, 2), "Bob", "How was your day?"),
        ChatMessage(datetime(2024, 3, 1, 10, 5), "Alice", "Pretty good"),
        ChatMessage(datetime(2024, 3, 1, 10, 7), "Bob", "What are you up to this weekend?"),
    ]
    logistical = [
        ChatMessage(datetime(2024, 3, 1, 10, 0), "Alice", "Hey there"),
        ChatMessage(datetime(2024, 3, 1, 10, 2), "Bob", "What time?"),
        ChatMessage(datetime(2024, 3, 1, 10, 5), "Alice", "Around 5"),
        ChatMessage(datetime(2024, 3, 1, 10, 7), "Bob", "Which room?"),
    ]
    r_pers = analyze_rapport(personal, "Alice", "Bob")
    r_log = analyze_rapport(logistical, "Alice", "Bob")
    assert r_pers.details["personal_questions"] == 2
    assert r_log.details["personal_questions"] == 0
    assert r_pers.details["friend_question_rate"] > r_log.details["friend_question_rate"]


def test_relative_latency_rewards_matched_slow_pacing():
    matched_slow = [
        ChatMessage(datetime(2024, 3, 1, 10, 0), "Alice", "Hey"),
        ChatMessage(datetime(2024, 3, 1, 10, 45), "Bob", "Hi there"),
        ChatMessage(datetime(2024, 3, 1, 11, 30), "Alice", "How is it going"),
        ChatMessage(datetime(2024, 3, 1, 12, 15), "Bob", "Pretty good"),
    ]
    asymmetric = [
        ChatMessage(datetime(2024, 3, 1, 10, 0), "Alice", "Hey"),
        ChatMessage(datetime(2024, 3, 1, 10, 45), "Bob", "Hi there"),
        ChatMessage(datetime(2024, 3, 1, 10, 47), "Alice", "How is it going"),
        ChatMessage(datetime(2024, 3, 1, 11, 32), "Bob", "Pretty good"),
    ]
    r_matched = analyze_rapport(matched_slow, "Alice", "Bob")
    r_asym = analyze_rapport(asymmetric, "Alice", "Bob")
    assert r_matched.latency_score > r_asym.latency_score


def test_unprompted_romantic_cues_outscore_mirrored_cues():
    unprompted = [
        ChatMessage(datetime(2024, 3, 1, 10, 0), "Alice", "Just finished my meeting"),
        ChatMessage(datetime(2024, 3, 1, 10, 2), "Bob", "Miss you!"),
        ChatMessage(datetime(2024, 3, 2, 11, 0), "Alice", "How is work going?"),
        ChatMessage(datetime(2024, 3, 2, 11, 5), "Bob", "Going well, busy afternoon"),
        ChatMessage(datetime(2024, 3, 3, 12, 0), "Alice", "Any plans later?"),
        ChatMessage(datetime(2024, 3, 3, 12, 5), "Bob", "Just reading a book"),
    ]
    mirrored = [
        ChatMessage(datetime(2024, 3, 1, 10, 0), "Alice", "Miss you!"),
        ChatMessage(datetime(2024, 3, 1, 10, 2), "Bob", "Miss you!"),
        ChatMessage(datetime(2024, 3, 2, 11, 0), "Alice", "How is work going?"),
        ChatMessage(datetime(2024, 3, 2, 11, 5), "Bob", "Going well, busy afternoon"),
        ChatMessage(datetime(2024, 3, 3, 12, 0), "Alice", "Any plans later?"),
        ChatMessage(datetime(2024, 3, 3, 12, 5), "Bob", "Just reading a book"),
    ]
    r_unp = analyze_rapport(unprompted, "Alice", "Bob")
    r_mir = analyze_rapport(mirrored, "Alice", "Bob")
    assert r_unp.details["unprompted_romantic_turns"] == 1
    assert r_mir.details["mirrored_romantic_turns"] == 1
    assert r_unp.romantic_signal_score > r_mir.romantic_signal_score


def test_momentum_detects_heating_up_vs_cooling_off():
    cooling = [
        ChatMessage(datetime(2024, 3, 1, 22, 0), "Alice", "Hey! How was your day?"),
        ChatMessage(datetime(2024, 3, 1, 22, 2), "Bob", "Honestly I feel so happy talking with you ❤️"),
        ChatMessage(datetime(2024, 3, 2, 22, 0), "Bob", "Miss you! Want to grab coffee just us? 😘"),
        ChatMessage(datetime(2024, 3, 2, 22, 2), "Alice", "Yes I'd love that!"),
        ChatMessage(datetime(2024, 3, 3, 22, 0), "Bob", "Can't wait to see you, sweet dreams ❤️"),
        ChatMessage(datetime(2024, 3, 3, 22, 1), "Alice", "Goodnight!"),
        ChatMessage(datetime(2024, 3, 4, 22, 0), "Bob", "Thinking of you tonight!"),
        ChatMessage(datetime(2024, 3, 4, 22, 2), "Alice", "Same here!"),
        # Recent 35%: suddenly cold/dry
        ChatMessage(datetime(2024, 3, 10, 14, 0), "Alice", "Hey, want to hang out this week?"),
        ChatMessage(datetime(2024, 3, 10, 17, 0), "Bob", "busy"),
        ChatMessage(datetime(2024, 3, 12, 14, 0), "Alice", "Everything okay?"),
        ChatMessage(datetime(2024, 3, 12, 18, 0), "Bob", "ok"),
        ChatMessage(datetime(2024, 3, 14, 14, 0), "Alice", "Let me know when you're free"),
        ChatMessage(datetime(2024, 3, 14, 19, 0), "Bob", "k"),
    ]
    r_cool = analyze_rapport(cooling, "Alice", "Bob")
    assert r_cool.details["momentum"] == "cooling_off"
    assert "Green Light" not in r_cool.confession_readiness


def test_multifactor_confidence_requires_days_and_sessions():
    single_day = [
        ChatMessage(datetime(2024, 3, 1, 10, i % 60), "Alice" if i % 2 == 0 else "Bob", "Hello there")
        for i in range(90)
    ]
    r_single = analyze_rapport(single_day, "Alice", "Bob")
    assert r_single.confidence == "low"
    assert r_single.details["active_days"] == 1

    multi_day = [
        ChatMessage(datetime(2024, 3, 1 + (i // 10), 10, i % 10), "Alice" if i % 2 == 0 else "Bob", "Hello there")
        for i in range(90)
    ]
    r_multi = analyze_rapport(multi_day, "Alice", "Bob")
    assert r_multi.confidence == "high"
    assert r_multi.details["active_days"] == 9

from __future__ import annotations

import argparse
import sys

from text_analyzer.parser import parse_chat
from text_analyzer.psychology import analyze_rapport
from text_analyzer.server import run_server
from text_analyzer.stats import compute_daily_stats, compute_response_times, summarize_chat
from text_analyzer.visualizer import plot_daily_trends, plot_emotion_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="text_analyzer",
        description="Analyze exported WhatsApp chats for rapport psychology, activity, and sentiment.",
    )
    parser.add_argument("chat_file", nargs="?", help="Path to exported WhatsApp .txt file")
    parser.add_argument("--you", help="Your display name in the chat")
    parser.add_argument("--friend", help="Friend's display name in the chat")
    parser.add_argument("--serve", action="store_true", help="Launch the local web dashboard")
    parser.add_argument("--port", type=int, default=8000, help="Port for --serve (default: 8000)")
    parser.add_argument("--save-plots", help="Directory to save PNG plots")
    parser.add_argument("--show", action="store_true", help="Display interactive matplotlib windows")
    parser.add_argument(
        "--sentiment",
        action="store_true",
        help="Run TextBlob + VADER sentiment analysis (requires textblob & nltk)",
    )
    parser.add_argument("--message", help="Draft message to score with the outcome heuristic")
    parser.add_argument(
        "--train-model",
        action="store_true",
        help="Train Random Forest sentiment model (requires scikit-learn & --sentiment)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.serve:
        run_server(port=args.port)
        return 0

    if not args.chat_file or not args.you or not args.friend:
        print("Error: chat_file, --you, and --friend are required unless --serve is specified.", file=sys.stderr)
        return 2

    try:
        messages = parse_chat(args.chat_file)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    summary = summarize_chat(messages, args.you, args.friend)
    daily = compute_daily_stats(messages, args.you, args.friend)
    rapport = analyze_rapport(messages, args.you, args.friend)

    print(
        f"Parsed {summary['total_messages']} messages "
        f"({args.you}: {summary['your_messages']}, {args.friend}: {summary['friend_messages']})"
    )
    if summary["avg_response_minutes"] is not None:
        print(f"Average {args.friend} response time: {summary['avg_response_minutes']:.2f} min")

    print(f"\nRapport Index: {rapport.overall_score}/100 | Romantic Escalation: {rapport.romantic_signal_score}/100 ({rapport.confidence} confidence)")
    print(f"Readiness: {rapport.confession_readiness}")
    print(f"Verdict: {rapport.verdict}")
    print(
        f"  Rapport -> LSM: {rapport.lsm_score} | Reciprocity: {rapport.reciprocity_score} | "
        f"Bids: {rapport.bids_score} | Latency: {rapport.latency_score} | Warmth: {rapport.warmth_score}"
    )
    print(
        f"  Romantic -> Dyadic: {rapport.dyadic_score} | Disclosure: {rapport.disclosure_score} | "
        f"Chronemic: {rapport.chronemic_score} | Affinity: {rapport.affinity_score}"
    )

    if args.save_plots or args.show:
        plot_daily_trends(daily, args.you, args.friend, save_dir=args.save_plots, show=args.show)

    if args.sentiment or args.message or args.train_model:
        from text_analyzer.sentiment import analyze_messages, predict_outcome

        rows = analyze_messages(messages)
        if args.save_plots or args.show:
            plot_emotion_summary(rows, args.friend, save_dir=args.save_plots, show=args.show)
        if args.message:
            print(predict_outcome(rows, args.friend, args.message))
        if args.train_model:
            from text_analyzer.model import train_predictive_model

            latencies = compute_response_times(messages, args.you, args.friend)
            try:
                _, report = train_predictive_model(rows, latencies)
                print(report)
            except ValueError as exc:
                print(f"Model skipped: {exc}", file=sys.stderr)
    return 0

from __future__ import annotations

import argparse
import sys

from text_analyzer.parser import parse_chat
from text_analyzer.stats import compute_daily_stats, compute_response_times, summarize_chat
from text_analyzer.visualizer import plot_daily_trends, plot_emotion_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="text_analyzer",
        description="Analyze exported WhatsApp chats for activity, response latency, and sentiment.",
    )
    parser.add_argument("chat_file", help="Path to exported WhatsApp .txt file")
    parser.add_argument("--you", required=True, help="Your display name in the chat")
    parser.add_argument("--friend", required=True, help="Friend's display name in the chat")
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
    try:
        messages = parse_chat(args.chat_file)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    summary = summarize_chat(messages, args.you, args.friend)
    daily = compute_daily_stats(messages, args.you, args.friend)
    print(f"Parsed {summary['total_messages']} messages ({args.you}: {summary['your_messages']}, {args.friend}: {summary['friend_messages']})")
    if summary["avg_response_minutes"] is not None:
        print(f"Average {args.friend} response time: {summary['avg_response_minutes']:.2f} min")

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

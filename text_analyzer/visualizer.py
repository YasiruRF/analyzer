from __future__ import annotations

from pathlib import Path

from text_analyzer.sentiment import SentimentRow
from text_analyzer.stats import DailyStats


def plot_daily_trends(
    stats: list[DailyStats],
    your_name: str,
    friend_name: str,
    save_dir: str | Path | None = None,
    show: bool = False,
) -> Path | None:
    """Plot daily message counts and response rate over time."""
    if not stats:
        return None

    import matplotlib.pyplot as plt

    days = [s.day for s in stats]
    yours = [s.your_messages for s in stats]
    friends = [s.friend_messages for s in stats]
    rates = [s.response_rate if s.response_rate is not None else 0.0 for s in stats]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax1.plot(days, yours, marker="o", label=your_name)
    ax1.plot(days, friends, marker="o", label=friend_name)
    ax1.set_title("Daily Message Volume")
    ax1.set_ylabel("Messages")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(days, rates, marker="o", color="tab:orange", label="Response Rate")
    ax2.set_title("Daily Response Rate (Friend / You)")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Ratio")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path: Path | None = None
    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "daily_trends.png"
        fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def plot_emotion_summary(
    rows: list[SentimentRow],
    friend_name: str,
    save_dir: str | Path | None = None,
    show: bool = False,
) -> Path | None:
    """Plot average VADER emotion scores for friend_name."""
    friend_rows = [r for r in rows if r.message.sender == friend_name]
    if not friend_rows:
        return None

    import matplotlib.pyplot as plt

    n = len(friend_rows)
    means = {
        "Positive": sum(r.pos for r in friend_rows) / n,
        "Negative": sum(r.neg for r in friend_rows) / n,
        "Neutral": sum(r.neu for r in friend_rows) / n,
        "Compound": sum(r.compound for r in friend_rows) / n,
    }

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(list(means.keys()), list(means.values()), color=["#48bb78", "#f56565", "#4299e1", "#ed8936"])
    ax.set_title(f"Average VADER Emotion Scores — {friend_name}")
    ax.set_ylabel("Score")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    out_path: Path | None = None
    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "emotion_summary.png"
        fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return out_path

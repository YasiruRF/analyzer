from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
from typing import Iterable

# Matches common WhatsApp export prefixes:
#   "3/8/24, 12:08 - Sender: Message"
#   "03/08/2024, 3:42 PM - Sender: Message"
#   "[3/8/24, 12:08:00 PM] Sender: Message"
_LINE_RE = re.compile(
    r"^\[?(\d{1,2}/\d{1,2}/\d{2,4}),\s*(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[APap][Mm])?)\]?\s*(?:-\s*)?([^:]+?):\s*(.*)$"
)

_IGNORED_MESSAGES = {"null", "<media omitted>"}
_DATE_FORMATS = ("%m/%d/%y", "%m/%d/%Y", "%d/%m/%y", "%d/%m/%Y")
_TIME_FORMATS = ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M:%S %p")


@dataclass(frozen=True)
class ChatMessage:
    timestamp: datetime
    sender: str
    message: str


def _parse_datetime(date_str: str, time_str: str) -> datetime | None:
    norm_time = " ".join(time_str.strip().upper().split())
    for dfmt in _DATE_FORMATS:
        try:
            d = datetime.strptime(date_str.strip(), dfmt).date()
        except ValueError:
            continue
        for tfmt in _TIME_FORMATS:
            try:
                t = datetime.strptime(norm_time, tfmt).time()
                return datetime.combine(d, t)
            except ValueError:
                continue
    return None


def parse_chat_lines(lines: Iterable[str]) -> list[ChatMessage]:
    """Parse WhatsApp chat export lines, preserving multi-line messages."""
    messages: list[ChatMessage] = []
    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        match = _LINE_RE.match(line)
        if match:
            date_str, time_str, sender, body = match.groups()
            if body.strip().lower() in _IGNORED_MESSAGES:
                continue
            ts = _parse_datetime(date_str, time_str)
            if ts is None:
                continue
            messages.append(ChatMessage(timestamp=ts, sender=sender.strip(), message=body.strip()))
        elif messages and line.strip():
            # Continuation of the previous multi-line message
            prev = messages[-1]
            messages[-1] = ChatMessage(
                timestamp=prev.timestamp,
                sender=prev.sender,
                message=f"{prev.message}\n{line.strip()}",
            )
    return messages


def parse_chat(file_path: str | Path) -> list[ChatMessage]:
    """Read and parse a WhatsApp chat export file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Chat file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        messages = parse_chat_lines(handle)

    if not messages:
        raise ValueError("No valid messages found in the chat file.")
    return messages

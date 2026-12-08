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

_IGNORED_MESSAGES = {
    "null",
    "<media omitted>",
    "this message was deleted",
    "you deleted this message",
    "image omitted",
    "video omitted",
    "audio omitted",
    "sticker omitted",
    "document omitted",
    "gif omitted",
    "contact card omitted",
}
_EDITED_SUFFIX_RE = re.compile(r"\s*<this message was edited>\s*$", re.IGNORECASE)
_SYSTEM_NOTICE_SUBSTRINGS = (
    "messages and calls are end-to-end encrypted",
    "your security code with",
    "changed the subject from",
    "changed this group's icon",
    "created group ",
)
_MDY_DATE_FORMATS = ("%m/%d/%y", "%m/%d/%Y", "%d/%m/%y", "%d/%m/%Y")
_DMY_DATE_FORMATS = ("%d/%m/%y", "%d/%m/%Y", "%m/%d/%y", "%m/%d/%Y")
_TIME_FORMATS = ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M:%S %p")


@dataclass(frozen=True)
class ChatMessage:
    timestamp: datetime
    sender: str
    message: str


def _infer_date_formats(date_strings: list[str]) -> tuple[str, ...]:
    """Infer whether a chat export uses DD/MM or MM/DD consistently across lines."""
    dmy_evidence = False
    mdy_evidence = False
    for date_str in date_strings:
        parts = date_str.strip().split("/")
        if len(parts) != 3:
            continue
        first, second = int(parts[0]), int(parts[1])
        if first > 12 and second <= 12:
            dmy_evidence = True
        elif second > 12 and first <= 12:
            mdy_evidence = True
    if dmy_evidence and not mdy_evidence:
        return _DMY_DATE_FORMATS
    return _MDY_DATE_FORMATS


def _parse_datetime(
    date_str: str,
    time_str: str,
    date_formats: tuple[str, ...] = _MDY_DATE_FORMATS,
) -> datetime | None:
    norm_time = " ".join(time_str.strip().upper().split())
    for dfmt in date_formats:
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
    raw_lines = [raw_line.rstrip("\r\n") for raw_line in lines]
    matches = [_LINE_RE.match(line) for line in raw_lines]
    date_formats = _infer_date_formats([m.group(1) for m in matches if m is not None])

    messages: list[ChatMessage] = []
    for line, match in zip(raw_lines, matches):
        if match:
            date_str, time_str, sender, body = match.groups()
            cleaned_body = _EDITED_SUFFIX_RE.sub("", body).strip()
            lower_body = cleaned_body.lower()
            lower_sender = sender.strip().lower()
            if not cleaned_body or lower_body in _IGNORED_MESSAGES:
                continue
            if any(
                notice in lower_body or notice in lower_sender
                for notice in _SYSTEM_NOTICE_SUBSTRINGS
            ):
                continue
            ts = _parse_datetime(date_str, time_str, date_formats=date_formats)
            if ts is None:
                continue
            messages.append(ChatMessage(timestamp=ts, sender=sender.strip(), message=cleaned_body))
        elif messages and line.strip():
            # Continuation of the previous multi-line message
            prev = messages[-1]
            cleaned_cont = _EDITED_SUFFIX_RE.sub("", line).strip()
            if cleaned_cont:
                messages[-1] = ChatMessage(
                    timestamp=prev.timestamp,
                    sender=prev.sender,
                    message=f"{prev.message}\n{cleaned_cont}",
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

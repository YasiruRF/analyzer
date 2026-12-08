from __future__ import annotations

from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit

from text_analyzer.parser import ChatMessage, parse_chat_lines
from text_analyzer.psychology import analyze_rapport
from text_analyzer.stats import compute_daily_stats, summarize_chat

_PUBLIC_DIR = Path(__file__).resolve().parent.parent / "public"
_WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_BODY_BYTES = 10 * 1024 * 1024  # 10 MiB

_HTML_CSP = (
    "default-src 'self'; "
    "style-src 'unsafe-inline'; "
    "script-src 'unsafe-inline'; "
    "img-src 'self' data:; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)


class _PayloadTooLargeError(Exception):
    """Raised when an HTTP request body exceeds MAX_BODY_BYTES."""


def _count_participants(messages: list[ChatMessage]) -> list[dict[str, object]]:
    counts = Counter(m.sender for m in messages)
    return [{"name": name, "count": count} for name, count in counts.most_common()]


def extract_participants(chat_text: str) -> list[dict[str, object]]:
    """Parse chat text and return participants sorted by message count."""
    messages = parse_chat_lines(chat_text.splitlines())
    return _count_participants(messages)


def analyze_payload(chat_text: str, your_name: str, friend_name: str) -> dict[str, object]:
    """Run full conversation parsing, daily stats, and psychological rapport analysis."""
    messages = parse_chat_lines(chat_text.splitlines())
    if not messages:
        raise ValueError("No valid WhatsApp messages could be parsed from the provided text.")

    summary = summarize_chat(messages, your_name, friend_name)
    daily = [
        {
            "day": d.day.isoformat(),
            "your_messages": d.your_messages,
            "friend_messages": d.friend_messages,
            "total_messages": d.total_messages,
            "response_rate": round(d.response_rate, 2) if d.response_rate is not None else None,
            "friend_avg_words": round(d.friend_avg_words, 1) if d.friend_avg_words is not None else None,
        }
        for d in compute_daily_stats(messages, your_name, friend_name)
    ]
    rapport = analyze_rapport(messages, your_name, friend_name).to_dict()
    participants = _count_participants(messages)
    return {
        "summary": summary,
        "daily_stats": daily,
        "rapport": rapport,
        "participants": participants,
    }


class AnalyzerRequestHandler(BaseHTTPRequestHandler):
    timeout = 15

    def version_string(self) -> str:
        return "text-analyzer"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send_security_headers(self, *, is_api: bool) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        if is_api:
            self.send_header("Cache-Control", "no-store")
        else:
            self.send_header("Content-Security-Policy", _HTML_CSP)

    def _send_json(self, status: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_security_headers(is_api=True)
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, object]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0:
            raise ValueError("Invalid Content-Length header")
        if length > MAX_BODY_BYTES:
            raise _PayloadTooLargeError(f"Request body exceeds {MAX_BODY_BYTES} bytes limit")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        route = urlsplit(self.path).path
        if route in ("/", "/index.html"):
            index_file = _PUBLIC_DIR / "index.html"
            if not index_file.is_file():
                index_file = _WEB_DIR / "index.html"
            if not index_file.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI entrypoint not found"})
                return
            data = index_file.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self._send_security_headers(is_api=False)
            self.end_headers()
            self.wfile.write(data)
            return

        if route == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        route = urlsplit(self.path).path
        if route not in ("/api/participants", "/api/analyze"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        try:
            body = self._read_json()
        except _PayloadTooLargeError as exc:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
            return
        except (ValueError, UnicodeDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
            return

        chat_text = body.get("chat_text")
        if not isinstance(chat_text, str) or not chat_text.strip():
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "chat_text must be a non-empty string"})
            return

        if route == "/api/participants":
            participants = extract_participants(chat_text)
            if not participants:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "No valid messages found in chat_text"})
                return
            self._send_json(HTTPStatus.OK, {"participants": participants})
            return

        your_name = body.get("your_name")
        friend_name = body.get("friend_name")
        if not isinstance(your_name, str) or not isinstance(friend_name, str):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Both your_name and friend_name must be strings"},
            )
            return
        your_name = your_name.strip()
        friend_name = friend_name.strip()
        if not your_name or not friend_name:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Both your_name and friend_name are required"},
            )
            return
        if your_name == friend_name:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "your_name and friend_name must be different"},
            )
            return
        try:
            result = analyze_payload(chat_text, your_name, friend_name)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self._send_json(HTTPStatus.OK, result)


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), AnalyzerRequestHandler)
    print(f"Text Analyzer UI running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    run_server()

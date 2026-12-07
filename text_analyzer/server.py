from __future__ import annotations

from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from text_analyzer.parser import parse_chat_lines
from text_analyzer.psychology import analyze_rapport
from text_analyzer.stats import compute_daily_stats, summarize_chat

_PUBLIC_DIR = Path(__file__).resolve().parent.parent / "public"
_WEB_DIR = Path(__file__).resolve().parent / "web"


def extract_participants(chat_text: str) -> list[dict[str, object]]:
    """Parse chat text and return participants sorted by message count."""
    messages = parse_chat_lines(chat_text.splitlines())
    counts = Counter(m.sender for m in messages)
    return [{"name": name, "count": count} for name, count in counts.most_common()]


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
    participants = extract_participants(chat_text)
    return {
        "summary": summary,
        "daily_stats": daily,
        "rapport": rapport,
        "participants": participants,
    }


class AnalyzerRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, object]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            index_file = _PUBLIC_DIR / "index.html"
            if not index_file.is_file():
                index_file = _WEB_DIR / "index.html"
            data = index_file.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if self.path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self._read_json()
        except Exception:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
            return

        chat_text = str(body.get("chat_text", ""))
        if not chat_text.strip():
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "chat_text is required"})
            return

        if self.path == "/api/participants":
            participants = extract_participants(chat_text)
            if not participants:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "No valid messages found in chat_text"})
                return
            self._send_json(HTTPStatus.OK, {"participants": participants})
            return

        if self.path == "/api/analyze":
            your_name = str(body.get("your_name", "")).strip()
            friend_name = str(body.get("friend_name", "")).strip()
            if not your_name or not friend_name:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Both your_name and friend_name are required"},
                )
                return
            try:
                result = analyze_payload(chat_text, your_name, friend_name)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, result)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})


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

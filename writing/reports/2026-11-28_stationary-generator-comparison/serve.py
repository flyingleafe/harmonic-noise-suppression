"""Serve the private listening report or its companion slide deck on loopback."""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import struct
from hashlib import file_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from prepare import ASSETS, CAMPAIGN, HERE, PRIVATE_RIGS, PRIVATE_SYNTHS, REPO, load

HOST, PORT = "127.0.0.1", 8778
RANGE = re.compile(r"bytes=(\d+)-(\d*)\Z")
SLIDES = REPO / "writing/slides/2026-11-28_generator-week"
LOUD_CACHE = SLIDES / ".cache/listening-v1"


def listening_copy(source: Path) -> Path:
    # Called only after resolving a permitted original. Never serve this cache as a directory.
    with source.open("rb") as stream:
        return LOUD_CACHE / (file_digest(stream, "sha256").hexdigest() + ".wav")


def wav_length(path: Path) -> float:
    """Check metadata without reading any waveform into memory."""
    with path.open("rb") as f:
        head = f.read(12)
        if head[:4] != b"RIFF" or head[8:] != b"WAVE":
            raise ValueError(f"Not a RIFF/WAVE preview: {path}")
        nbytes = None
        fmt = None
        size = path.stat().st_size
        while f.tell() <= size - 8:
            tag, n = struct.unpack("<4sI", f.read(8))
            offset = f.tell()
            if offset + n > size:
                raise ValueError(f"Short preview chunk: {path}")
            if tag == b"fmt " and n >= 16:
                fmt = struct.unpack("<HHIIHH", f.read(16))
            elif tag == b"data":
                nbytes = n
            f.seek(offset + n + (n % 2))
        if fmt:
            codec, channels, sr, byte_rate, align, bits = fmt
            if (
                codec == 3
                and channels == 1
                and sr in (8000, 16000)
                and align == 4
                and bits == 32
                and byte_rate == sr * align
                and nbytes
                and nbytes % align == 0
                and nbytes <= byte_rate
            ):
                return nbytes / byte_rate
        raise ValueError(f"Expected mono 8/16 kHz IEEE-float WAV, no more than one second: {path}")


def previews():
    allow, manifest = {}, {}
    root = (CAMPAIGN / "scores").resolve()
    for rig, row in load(ASSETS / "private-listen.json").items():
        if rig not in PRIVATE_RIGS:
            raise ValueError(f"Unexpected preview rig: {rig}")
        methods = PRIVATE_SYNTHS | ({"real"} if rig != "kuleuven" else set())
        for method, source in row["methods"].items():
            path = (REPO / source).resolve(strict=True)
            parts = path.relative_to(root).parts
            if (
                method not in methods
                or len(parts) != 4
                or parts[1:] != ("listen", rig, f"{method}.wav")
            ):
                raise ValueError(f"Not an allowed preview: {source}")
            route = f"/private-preview/{rig}/{method}.wav"
            length = wav_length(path)
            manifest.setdefault(rig, {"id": row["id"], "methods": {}})["methods"][method] = {
                "url": route,
                "duration_s": length,
            }
            allow[route] = path
    return allow, (json.dumps(manifest, separators=(",", ":")) + "\n").encode()


class Handler(BaseHTTPRequestHandler):
    def answer(self, head=False):
        if self.headers.get("Host") != self.server.authority:
            self.send_error(404)
            return
        route = unquote(urlsplit(self.path).path)
        if route in {"/", "/index.html", self.server.page_route}:
            self.send_file(self.server.page, "text/html; charset=utf-8", head)
            return
        origin = "http://" + self.server.authority
        if (
            self.headers.get("Sec-Fetch-Site", "none") not in {"none", "same-origin"}
            or self.headers.get("Origin", origin) != origin
        ):
            self.send_error(404)
            return
        if self.server.slide_assets and route == "/dataset-survey.html":
            self.send_file(CAMPAIGN / "survey/index.html", "text/html; charset=utf-8", head)
            return
        if self.server.slide_assets and route == "/slides.pdf":
            path = SLIDES / "slides.pdf"
            if not path.is_file() or path.stat().st_mtime < self.server.page.stat().st_mtime:
                self.send_error(404, "Print the current presentation first")
                return
            self.send_file(path, "application/pdf", head)
            return
        if self.server.slide_assets and route.startswith(("/assets/", "/slides_files/")):
            root = SLIDES / route.split("/")[1]
            path = (SLIDES / route.lstrip("/")).resolve()
            mime = {
                ".webp": "image/webp",
                ".woff2": "font/woff2",
                ".woff": "font/woff",
                ".ogg": "audio/ogg",
                ".tsv": "text/tab-separated-values",
            }.get(path.suffix.lower(), mimetypes.guess_type(path.name)[0])
            if not path.is_relative_to(root) or not path.is_file() or not mime:
                self.send_error(404)
                return
            self.send_file(path, mime, head, allow_range=mime.startswith("audio/"))
            return
        if self.path == "/audition-manifest.json":
            self.headers_for(200, "application/json", len(self.server.audition))
            self.end_headers()
            if not head:
                self.wfile.write(self.server.audition)
            return
        path = self.server.allowed.get(route)
        if path is None:
            self.send_error(404)
            return
        self.send_file(path, "audio/wav", head, allow_range=True)

    def headers_for(self, status, mime, size):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")

    def send_file(self, path, mime, head, allow_range=False):
        if (
            self.server.slide_assets
            and mime.startswith("audio/")
            and urlsplit(self.path).query == "level=loud"
        ):
            path = listening_copy(path)
            if not path.is_file():
                self.send_error(404, "The listening copy for this excerpt has not been prepared")
                return
        with path.open("rb") as f:
            size = path.stat().st_size
            start, end = 0, size - 1
            status = 200
            if allow_range and self.headers.get("Range"):
                match = RANGE.fullmatch(self.headers["Range"])
                if not match:
                    self.send_error(416)
                    return
                start = int(match[1])
                end = min(end, int(match[2])) if match[2] else end
                if start > end:
                    self.send_error(416)
                    return
                status = 206
            remaining = end - start + 1
            self.headers_for(status, mime, remaining)
            if allow_range:
                self.send_header("Accept-Ranges", "bytes")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if not head:
                f.seek(start)
                while remaining:
                    data = f.read(min(remaining, 65536))
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining -= len(data)

    def do_GET(self):
        self.answer()

    def do_HEAD(self):
        self.answer(head=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--slides", action="store_true", help="Serve the supervisor presentation on port 8779"
    )
    args = parser.parse_args()
    port = 8779 if args.slides else PORT
    page = SLIDES / "slides.html" if args.slides else HERE / "index.html"
    if not page.is_file():
        raise SystemExit(f"Render {page.name} before serving it")
    allowed, audition = previews()
    with ThreadingHTTPServer((HOST, port), Handler) as server:
        server.authority = f"{HOST}:{port}"
        server.page = page
        server.page_route = "/" + page.name
        server.slide_assets = args.slides
        server.allowed = allowed
        server.audition = audition
        print(
            f"http://{server.authority}/{page.name} ({len(allowed)} private previews)", flush=True
        )
        server.serve_forever()

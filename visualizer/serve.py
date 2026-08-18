#!/usr/bin/env python3
"""Refresh job metrics and serve the JacobianODE Observatory locally."""

from __future__ import annotations

import argparse
import contextlib
import os
import threading
import time
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from export_runs import export_runs


class ObservatoryHandler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def log_message(self, format: str, *args: object) -> None:
        print(f"[{self.log_date_time_string()}] {format % args}")


def main() -> None:
    site_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--outputs",
        type=Path,
        default=site_dir.parent / "outputs" / "autonomous_benchmark" / "training" / "jacobianode",
    )
    parser.add_argument("--watch", type=float, default=30, help="Refresh interval in seconds; 0 disables watching")
    parser.add_argument("--open", action="store_true", help="Open the site in your default browser")
    parser.add_argument("--no-refresh", action="store_true", help="Do not index output files before serving")
    args = parser.parse_args()

    destination = site_dir / "data" / "job-runs.json"

    def refresh() -> None:
        try:
            payload = export_runs(args.outputs.resolve(), destination)
            counts = payload["summary"]
            print(
                f"Metrics refreshed: {counts['runs']} runs "
                f"({counts['complete']} complete, {counts['running']} running, {counts['failed']} failed)"
            )
        except Exception as error:  # Keep the existing snapshot if outputs are temporarily incomplete.
            print(f"Metrics refresh skipped: {error}")

    if not args.no_refresh:
        refresh()

    stop = threading.Event()
    if args.watch > 0 and not args.no_refresh:
        def watch_outputs() -> None:
            while not stop.wait(args.watch):
                refresh()
        threading.Thread(target=watch_outputs, daemon=True).start()

    os.chdir(site_dir)
    server = ThreadingHTTPServer((args.host, args.port), ObservatoryHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"JacobianODE Observatory is available at {url}")
    print("Press Ctrl+C to stop.")
    if args.open:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        with contextlib.suppress(Exception):
            server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()

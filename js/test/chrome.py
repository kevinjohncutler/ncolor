"""Run a test module in headless Chrome: ``chrome.py [module] [seconds]``.

Serves js/ with the headers that allow threads, opens page.html, prints what
it logs, and always closes the browser, at the latest when time runs out.
Needs Playwright and an installed Chrome; Playwright's own build has no WebGPU.
"""
import functools
import http.server
from pathlib import Path
import sys
import threading
import time

from playwright.sync_api import sync_playwright


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".wasm": "application/wasm"}

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):
        pass


def main(module="gpu.mjs", seconds=100, root=Path(__file__).resolve().parents[1]):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(root)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=["--enable-unsafe-webgpu"])
            try:
                page = browser.new_page()
                page.on("pageerror", lambda e: print("PAGE ERROR", e, flush=True))
                page.goto(f"http://127.0.0.1:{server.server_port}/test/page.html?{module}")
                deadline, seen, status = time.monotonic() + float(seconds), 0, None
                while status is None and time.monotonic() < deadline:
                    time.sleep(0.2)
                    status, lines = page.evaluate("[window.status_ ?? null, window.lines ?? []]")
                    for line in lines[seen:]:
                        print(line, flush=True)
                    seen = len(lines)
                if status is None:
                    print("OUT OF TIME")
                return 1 if status is None else status
            finally:
                browser.close()
    finally:
        server.shutdown()


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))

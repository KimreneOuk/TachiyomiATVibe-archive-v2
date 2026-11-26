"""Quick draft GUI: one command serves the page on loopback and opens it in your browser."""
import argparse
import socket
import sys
import threading
import webbrowser
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parents[1]  # `config` and `engines` import from here
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import uvicorn

from quick_draft.app import build_app
from quick_draft.config import PORT


def main():
    ap = argparse.ArgumentParser(description="Quick draft GUI: plain MCV2 drafts for pages you pick")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true", help="do not open the page in a browser")
    args = ap.parse_args()
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind(("127.0.0.1", args.port))
    except OSError:
        sys.exit(f"[quick draft] port {args.port} is already in use; is the tool already open?")
    finally:
        probe.close()

    url = f"http://127.0.0.1:{args.port}/"
    print(f"[quick draft] {url}   (close this window or press Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(build_app(), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

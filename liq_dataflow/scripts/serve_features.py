from __future__ import annotations

import argparse
from functools import partial
import http.server
from pathlib import Path


class _H5AsHTMLHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = http.server.SimpleHTTPRequestHandler.extensions_map.copy()
    extensions_map.update({".h5": "text/html; charset=utf-8"})

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a directory, rendering *.h5 as HTML.")
    parser.add_argument("--dir", type=Path, default=Path.cwd(), help="Directory to serve.")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on.")
    args = parser.parse_args()

    handler = partial(_H5AsHTMLHandler, directory=str(args.dir))
    server = http.server.ThreadingHTTPServer(("0.0.0.0", args.port), handler)
    print(f"Serving {args.dir} on http://0.0.0.0:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()


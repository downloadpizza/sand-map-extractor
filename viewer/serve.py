#!/usr/bin/env python3
"""Static file server for the SAND 3D viewer with caching disabled — so a re-baked .glb.gz /
manifest.json / index.html is always fetched fresh. Serves the current directory.

    python serve.py [port]        # default 8000

Then open http://localhost:8000/ in Chrome/Edge (the viewer needs DecompressionStream to inflate
the .glb.gz files, and loads three.js from a CDN, so it wants internet on first open).
"""
import os
import sys
from http.server import HTTPServer, SimpleHTTPRequestHandler


class NoCache(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"SAND 3D viewer on http://localhost:{port}/  (Ctrl-C to stop)")
    HTTPServer(("0.0.0.0", port), NoCache).serve_forever()

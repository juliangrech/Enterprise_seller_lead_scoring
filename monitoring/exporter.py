from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

METRICS = Path("/app/artifacts/batch_metrics.prom")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/metrics":
            self.send_error(404)
            return

        if not METRICS.exists():
            self.send_error(503, "Metrics file missing")
            return

        content = METRICS.read_bytes()

        self.send_response(200)
        self.send_header(
            "Content-Type",
            "text/plain; version=0.0.4; charset=utf-8"
        )
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


if __name__ == "__main__":
    print("Batch metrics exporter listening on port 9108")
    ThreadingHTTPServer(
        ("0.0.0.0", 9108), Handler
    ).serve_forever()

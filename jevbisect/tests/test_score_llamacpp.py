"""The kBench local scorer against fake `llama serve` and Ollama endpoints."""

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest

from reports.kbench import score_ollama

MODEL = "clef-flash:9b-q4_K_M"


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/api/"):
            return self.reply({"version": "0", "models": [{"name": MODEL, "digest": "d"}]})
        self.reply({"data": [{"id": MODEL, "architecture": {"output_modalities": ["decisions"]}}]}
                   if self.path == "/v1/models" else
                   {"model_path": self.server.file, "total_slots": 1})

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.server.calls += 1
        if self.server.calls > self.server.good:
            return self.reply({"error": {"message": "input (9 tokens) is too large to process"}}, 500)
        self.reply({"model": MODEL, "answers": {"introduces_failure": {"type": "noul", "noul": .25}},
                    "usage": {"input_tokens": 5, "output_tokens": 0}})

    def log_message(self, *args):
        pass


class LlamaCppScoring(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.calls, self.server.good, self.server.file = 0, 10 ** 9, "/m/Clef-Flash-Q4_K_M.gguf"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.root = Path(folder.name)
        run = self.root / "run"
        commits = [{"sha": f"{i:040x}", "message": f"m{i}", "diff": f"+line {i}\n"} for i in range(30)]
        (run / "bugs/b").mkdir(parents=True)
        (run / "bugs/b/input.json").write_text(json.dumps({
            "schema_version": 1, "order": "newest_first", "source": {},
            "issue": {"title": "t", "description": "d"}, "commits": commits}))
        (run / "manifest.json").write_text(json.dumps({
            "total_bugs": 1, "model": "jev-1.14.0", "max_request_bytes": 18432,
            "question_version": "issue-commit-v2",
            "entries": [{"bug": "b", "status": "prepared", "candidates": 30}]}))

    def score(self, backend="llamacpp", model=MODEL):
        with contextlib.redirect_stdout(io.StringIO()):
            return score_ollama.main([
                "--backend", backend, "--model", model, "--run", "--host", "127.0.0.1",
                "--port", str(self.server.server_port), "--run-dir", str(self.root / "run"),
                "--output-dir", str(self.root / "out"), "--cache-dir", str(self.root / "cache")])

    def test_stops_on_repeated_failures_then_resumes(self):
        self.server.good = 7
        with self.assertRaisesRegex(SystemExit, "Rerun to resume"):
            self.score()
        self.assertLess(self.server.calls, 30)
        self.server.good, self.server.calls = 10 ** 9, 0
        self.assertEqual(self.score(), 0)
        self.assertEqual(self.server.calls, 23)  # The seven finished answers are not sent again.
        saved = json.loads((self.root / "out/bugs/b/scores.json").read_text())
        self.assertEqual((saved["score_source"], len(saved["commits"])), ("llamacpp", 30))
        self.server.calls = 0
        self.assertEqual(self.score(), 0)
        self.assertEqual(self.server.calls, 0)

    def test_accepts_a_router_that_names_no_file(self):
        self.server.file = "none"
        self.assertEqual(self.score(), 0)

    def test_ollama_over_the_network(self):
        with self.assertRaisesRegex(SystemExit, "has no model"):
            self.score("ollama", "missing:q8_0")
        self.assertEqual(self.server.calls, 0)
        self.assertEqual(self.score("ollama"), 0)
        self.assertEqual(self.server.calls, 30)

    def test_rejects_another_quantization(self):
        self.server.file = "/m/Clef-Flash-Q8_0.gguf"
        with self.assertRaisesRegex(SystemExit, "different quantizations"):
            self.score()


if __name__ == "__main__":
    unittest.main()

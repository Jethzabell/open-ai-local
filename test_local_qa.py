from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from local_qa import Excerpt, ask, collect, retrieve


class LocalQATests(unittest.TestCase):
    def test_retrieval_and_citations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "desk.md").write_text("The walnut desk is 60 inches wide.", encoding="utf-8")
            (root / "other.txt").write_text("The dog is asleep.", encoding="utf-8")
            (root / ".credentials.txt").write_text("walnut desk walnut desk", encoding="utf-8")
            hits = retrieve("How wide is the walnut desk?", collect(root), 4)
            self.assertEqual([(hit.source, hit.line) for hit in hits], [("desk.md", 1)])
            self.assertEqual(retrieve("unrelated", collect(root), 4), [])

    def test_unicode_query_and_actual_start_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cafe.md"
            path.write_text("\n\nEl café cuesta diez euros.\n", encoding="utf-8")
            hits = retrieve("¿Cuanto cuesta el cafe?", collect(path), 1)
            self.assertEqual([(hit.source, hit.line, hit.text) for hit in hits],
                             [("cafe.md", 3, "El café cuesta diez euros.")])

    def test_distinct_words_rank_above_repetition(self):
        hits = retrieve("walnut desk", [
            Excerpt("first.txt", 1, "walnut walnut walnut"),
            Excerpt("second.txt", 1, "walnut desk"),
        ], 1)
        self.assertEqual(hits[0].source, "second.txt")

    def test_matching_boundary_keeps_best_excerpt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "boundary.md"
            path.write_text("\n" * 5 + "walnut\ndesk", encoding="utf-8")
            hits = retrieve("walnut desk", collect(path), 4)
            self.assertEqual(hits, [Excerpt("boundary.md", 6, "walnut\ndesk")])

    def run_cli(self, *args):
        cli = Path(__file__).with_name("local_qa.py")
        return subprocess.run([sys.executable, str(cli), *args], capture_output=True,
                              text=True, encoding="utf-8", timeout=10)

    def test_json_excerpts_and_no_match(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.md"
            path.write_text("\nCafé $5", encoding="utf-8")
            report = self.run_cli(str(path), "cafe", "--excerpts-only", "--json")
            self.assertEqual(report.returncode, 0, report.stderr)
            self.assertEqual(json.loads(report.stdout), {
                "answer": None,
                "sources": [{"id": 1, "file": "notes.md", "line": 2, "text": "Café $5"}],
            })
            report = self.run_cli(str(path), "dog", "--excerpts-only", "--json")
            self.assertEqual(report.returncode, 0, report.stderr)
            self.assertEqual(json.loads(report.stdout), {"answer": None, "sources": []})

    def test_cli_rejects_invalid_port(self):
        report = self.run_cli("unused.md", "desk", "--model", "demo", "--port", "0")
        self.assertEqual(report.returncode, 2)
        self.assertIn("port must be between 1 and 65535", report.stderr)
        self.assertFalse(report.stdout)

    def test_ollama_request(self):
        requests = []

        class FakeOllama(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, body):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def do_GET(self):
                requests.append(self.path)
                self.reply({"models": [{"name": "demo:latest"}]})

            def do_POST(self):
                requests.append(self.path)
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(request)
                self.reply({"message": {"content": "60 inches [1]."}})

        with ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                self.assertEqual(
                    ask("demo", "How wide?", [Excerpt("desk.md", 1, "60 inches")], server.server_port),
                    "60 inches [1].",
                )
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "notes.md"
                    path.write_text("walnut desk", encoding="utf-8")
                    report = self.run_cli(str(path), "desk", "--model", "demo",
                                          "--port", str(server.server_port), "--json")
                    self.assertEqual(report.returncode, 0, report.stderr)
                    result = json.loads(report.stdout)
                    self.assertEqual(result["answer"], "60 inches [1].")
                    self.assertEqual(result["sources"][0]["file"], "notes.md")
            finally:
                server.shutdown()
                worker.join()
        self.assertEqual(requests[:2], ["/api/tags", "/api/chat"])
        self.assertFalse(requests[2]["stream"])
        self.assertEqual(json.loads(requests[2]["messages"][1]["content"])["excerpts"],
                         [{"source": "1", "text": "60 inches"}])

    def test_cloud_model_rejected_before_network(self):
        with self.assertRaisesRegex(ValueError, "cloud model"):
            ask("demo:cloud", "question", [])


if __name__ == "__main__":
    unittest.main()

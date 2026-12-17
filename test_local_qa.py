from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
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

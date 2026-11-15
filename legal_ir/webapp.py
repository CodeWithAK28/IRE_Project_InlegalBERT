"""
Small web demo: type a query, see the ranked judgments, rate the ranking (0 / 0.25 / 0.5 / 0.75 / 1).

Standard library only (http.server), so no extra dependency is needed:

    python main.py serve                 # http://127.0.0.1:8000
    python main.py serve --port 8080 --no-dense

Endpoints
    GET  /               the page (legal_ir/web/index.html)
    GET  /api/config     available modes + default hybrid setting
    POST /api/search     {query, mode, k, alpha}  -> processed query + ranked judgments + search_id
    POST /api/feedback   {search_id, rating, comment}  -> stored record + updated summary
    GET  /api/summary    feedback summary (MFS per retriever / query type)
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .feedback import FeedbackStore, parse_rating
from .retriever import LegalRetriever, SearchConfig

PAGE = Path(__file__).resolve().parent / "web" / "index.html"
MAX_K = 20
KEEP_SEARCHES = 500      # searches remembered for later rating


def serve(retr: LegalRetriever, cfg: SearchConfig, store: FeedbackStore, host: str = "127.0.0.1", port: int = 8000):
    lock = threading.Lock()                       # one search at a time (model + numpy buffers)
    searches: "OrderedDict[str, tuple]" = OrderedDict()
    modes = ["hybrid", "dense", "bm25"] if retr.encoder is not None else ["bm25"]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, obj, status=200):
            body = json.dumps(obj, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if self.path.split("?")[0] in ("/", "/index.html"):
                body = PAGE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/config":
                self._json({"modes": modes, "mode": cfg.mode if cfg.mode in modes else modes[0],
                            "alpha": cfg.alpha, "fusion": cfg.fusion,
                            "n_passages": len(retr.passages), "n_cases": retr.n_cases})
            elif self.path == "/api/summary":
                self._json(store.summary())
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            try:
                data = self._body()
            except (ValueError, json.JSONDecodeError):
                return self._json({"error": "invalid JSON"}, 400)
            if self.path == "/api/search":
                return self._search(data)
            if self.path == "/api/feedback":
                return self._feedback(data)
            self._json({"error": "not found"}, 404)

        def _search(self, data):
            query = str(data.get("query", "")).strip()
            if not query:
                return self._json({"error": "empty query"}, 400)
            mode = data.get("mode") if data.get("mode") in modes else modes[0]
            try:
                k = max(1, min(MAX_K, int(data.get("k", 5))))
                alpha = float(data["alpha"]) if data.get("alpha") not in (None, "") else cfg.alpha
            except (TypeError, ValueError):
                return self._json({"error": "bad k / alpha"}, 400)
            c = replace(cfg, mode=mode, alpha=min(1.0, max(0.0, alpha)))
            t0 = time.time()
            sid = uuid.uuid4().hex[:12]
            with lock:
                pq, hits = retr.search(query, k=k, cfg=c)
                searches[sid] = (pq, c, hits)
                while len(searches) > KEEP_SEARCHES:
                    searches.popitem(last=False)
            self._json({"search_id": sid, "ms": round((time.time() - t0) * 1000),
                        "query": {"raw": pq.raw, "type": pq.query_type, "citations": pq.citations,
                                  "phrases": pq.phrases, "tokens": pq.tokens[:30]},
                        "config": {"mode": c.mode, "alpha": c.alpha, "fusion": c.fusion},
                        "hits": [asdict(h) for h in hits]})

        def _feedback(self, data):
            try:
                rating = parse_rating(data.get("rating"))
            except (TypeError, ValueError) as e:
                return self._json({"error": str(e)}, 400)
            with lock:
                found = searches.pop(data.get("search_id"), None)    # one rating per search
            if found is None:
                return self._json({"error": "unknown or expired search_id - run the search again"}, 404)
            pq, c, hits = found
            rec = store.add(pq, c, hits, rating, source="web", comment=str(data.get("comment", ""))[:500])
            self._json({"ok": True, "record_id": rec["id"], "summary": store.summary()})

    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"[web] open http://{host}:{port}   (feedback -> {store.path})   Ctrl+C to stop", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        httpd.server_close()

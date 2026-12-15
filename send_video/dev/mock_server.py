"""Local mock of the upload Worker, for testing the recorder on this laptop.

Serves ../site and implements the same /api/* endpoints as worker/worker.js,
writing uploads to dev/_uploads/beta/<participant>/... instead of R2.
Camera access needs a secure context, so open http://localhost:8787 on the
laptop itself (a phone on the LAN would need https).

    C:\\Tool\\python\\python.exe send_video\\dev\\mock_server.py

Invite codes default to {"TEST01": "P99"}; override with env INVITE_CODES (JSON).
This file is for local testing only and is NOT deployed.
"""

import json
import os
import re
import shutil
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
SITE = HERE.parent / "site"
OUT = HERE / "_uploads"
MPU = OUT / "_multipart"
PORT = int(os.environ.get("PORT", "8787"))
CODES = {k.strip().upper(): v for k, v in json.loads(os.environ.get("INVITE_CODES", '{"TEST01": "P99"}')).items()}

STAMP_RE = re.compile(r"^\d{8}-\d{6}$")
KEY_PREFIX = "beta"  # 与 worker.js 的 KEY_PREFIX 保持一致
KEY_RE = re.compile(rf"^{KEY_PREFIX}/[A-Za-z0-9_-]{{1,32}}/\d{{8}}-\d{{6}}_trip[1-3]\.(webm|mp4)$")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(SITE), **kw)

    # ---- helpers
    def send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def who(self):
        return CODES.get((self.headers.get("X-Invite-Code") or "").strip().upper())

    def owns(self, key, who):
        return isinstance(key, str) and KEY_RE.match(key) and key.startswith(f"{KEY_PREFIX}/{who}/")

    # ---- routes
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/config.js":  # 本机测试时 API 走同一个 origin
            body = b'window.RECORDER_CONFIG = { API_BASE: "" };\n'
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/health":
            return self.send_json({"ok": True})
        return super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        who = self.who()
        if not who:
            return self.send_json({"error": "invalid invite code", "code": "bad_code"}, 401)
        body = self.read_json()

        if path == "/api/session":
            return self.send_json({"participant": who})

        if path == "/api/upload/create":
            trip, stamp, ext = body.get("trip"), str(body.get("stamp")), body.get("ext")
            if trip not in (1, 2, 3) or not STAMP_RE.match(stamp) or ext not in ("webm", "mp4"):
                return self.send_json({"error": "bad request", "code": "bad_request"}, 400)
            key = f"{KEY_PREFIX}/{who}/{stamp}_trip{trip}.{ext}"
            if (OUT / key).exists():
                return self.send_json({"error": "already uploaded", "code": "exists", "key": key}, 409)
            upload_id = uuid.uuid4().hex
            (MPU / upload_id).mkdir(parents=True)
            (MPU / upload_id / "_key").write_text(key)
            return self.send_json({"key": key, "uploadId": upload_id})

        if path == "/api/upload/complete":
            key, upload_id = body.get("key"), body.get("uploadId")
            if not self.owns(key, who):
                return self.send_json({"error": "bad key", "code": "bad_request"}, 403)
            dest = OUT / key
            if upload_id:
                d = MPU / str(upload_id)
                if d.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with open(dest, "wb") as f:
                        for p in sorted(body.get("parts", []), key=lambda p: p["partNumber"]):
                            with open(d / str(p["partNumber"]), "rb") as part:
                                shutil.copyfileobj(part, f)
                    shutil.rmtree(d)
            if not dest.exists():
                return self.send_json({"error": "video not found", "code": "no_such_upload"}, 404)
            meta = body.get("metadata") or {}
            meta.update(participant_code=who, object_key=key, object_size_bytes=dest.stat().st_size)
            dest.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[mock] saved {key} ({dest.stat().st_size} bytes)")
            return self.send_json({"ok": True, "key": key, "size": dest.stat().st_size})

        if path == "/api/upload/abort":
            shutil.rmtree(MPU / str(body.get("uploadId")), ignore_errors=True)
            return self.send_json({"ok": True})

        return self.send_json({"error": "not found"}, 404)

    def do_PUT(self):
        u = urlparse(self.path)
        if u.path != "/api/upload/part":
            return self.send_json({"error": "not found"}, 404)
        who = self.who()
        if not who:
            return self.send_json({"error": "invalid invite code", "code": "bad_code"}, 401)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if not self.owns(q.get("key"), who):
            return self.send_json({"error": "bad key", "code": "bad_request"}, 403)
        d = MPU / q.get("uploadId", "")
        if not q.get("uploadId") or not d.exists():
            return self.send_json({"error": "upload expired", "code": "no_such_upload"}, 404)
        n = int(self.headers.get("Content-Length") or 0)
        part = int(q["partNumber"])
        with open(d / str(part), "wb") as f:
            remaining = n
            while remaining:
                buf = self.rfile.read(min(remaining, 1 << 20))
                if not buf:
                    break
                f.write(buf)
                remaining -= len(buf)
        return self.send_json({"partNumber": part, "etag": uuid.uuid4().hex})


if __name__ == "__main__":
    MPU.mkdir(parents=True, exist_ok=True)
    print(f"Mock recorder at http://localhost:{PORT}  (invite codes: {list(CODES)})")
    print(f"Uploads go to {OUT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()

"""Local unit test of the trigger() function in cloud/modal_app.py.
modal and fastapi are replaced by stubs so nothing is deployed and no cloud job is started."""
import os, sys, types, contextlib
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
class HTTPException(Exception):
    def __init__(self, status_code, detail): self.status_code, self.detail = status_code, detail
fa = types.ModuleType("fastapi"); fa.HTTPException = HTTPException; fa.Request = object
sys.modules["fastapi"] = fa
class _Img:
    def __getattr__(self, n): return lambda *a, **k: self
    def imports(self): return contextlib.nullcontext()
class _App:
    def __init__(self, *a, **k): pass
    def function(self, *a, **k): return lambda f: f
    def local_entrypoint(self, *a, **k): return lambda f: f
md = types.ModuleType("modal")
md.Image = types.SimpleNamespace(debian_slim=lambda **k: _Img())
md.Secret = types.SimpleNamespace(from_name=lambda n: None)
md.App = _App
md.fastapi_endpoint = lambda **k: (lambda f: f)
sys.modules["modal"] = md
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "cloud"))
import modal_app
spawned = []
class _Fn:
    def __init__(s, n): s.n = n
    def spawn(s, arg): spawned.append((s.n, arg)); return types.SimpleNamespace(object_id="fc-local")
modal_app.process_recording = _Fn("process_recording"); modal_app.rebuild_report = _Fn("rebuild_report")
os.environ["MODAL_TRIGGER_SECRET"] = "local-test-secret-not-production"
class Req:
    def __init__(s, auth=None): s.headers = {} if auth is None else {"authorization": auth}
def run(payload, req):
    try: return 200, modal_app.trigger(payload, req)
    except HTTPException as e: return e.status_code, {"detail": e.detail}
good = "Bearer local-test-secret-not-production"
cases = [
 ("TC1", "Missing shared secret", {"key": "beta/P04/20261109-110537_trip1.mp4"}, Req(), 401, "unauthorized"),
 ("TC2", "Invalid shared secret", {"key": "beta/P04/20261109-110537_trip1.mp4"}, Req("Bearer wrong-secret"), 401, "unauthorized"),
 ("TC3", "Valid secret, malformed key", {"key": "beta/../secret/x.mov"}, Req(good), 400, "invalid recording key"),
 ("TC4", "Valid secret, valid key", {"key": "beta/P04/20261109-110537_trip1.mp4"}, Req(good), 200, "queued"),
]
p = 0
for tc, cond, payload, req, es, em in cases:
    before = len(spawned)
    st, body = run(payload, req)
    if es == 200: ok = st == 200 and body.get("queued") is True and len(spawned) == before + 1
    else: ok = st == es and str(body["detail"]).startswith(em) and len(spawned) == before
    p += ok
    print(f"{tc} | {cond} | expected {es} {em!r} | actual {st} {body} | jobs spawned {len(spawned)-before} | {'Passed' if ok else 'FAILED'}")
print(f"passed {p} of {len(cases)}")

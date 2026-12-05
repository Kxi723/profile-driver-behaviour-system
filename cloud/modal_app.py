"""Modal 云端处理入口：把 src/cloud_job.py 部署成按次计费的无伺服器容器。

部署（从专案根目录执行）：
    modal deploy cloud/modal_app.py

本机直接触发云端测试（不经由 Worker）：
    modal run cloud/modal_app.py --key beta/P04/20261109-110537_trip1.mp4
    modal run cloud/modal_app.py --person P04

帮既有参与者预建网站账号并灌入本机已抽取的 *_frames.csv（自动生成报告）：
    modal run cloud/modal_app.py --seed P01 --email participant1@gmail.com --password "P@ssw0rd"

需要在 Modal Dashboard → Secrets 建立名为 `fyp-r2` 的 Custom Secret，包含 5 个栏位：
    R2_ACCOUNT_ID          Cloudflare 帐号 ID
    R2_ACCESS_KEY_ID       R2 API Token (Object Read & Write)
    R2_SECRET_ACCESS_KEY   R2 API Token Secret
    R2_BUCKET              R2 bucket 名称
    MODAL_TRIGGER_SECRET   自订长随机密钥（与 Cloudflare Worker 共用，防外人呼叫）
"""

from __future__ import annotations

import hmac
import os
import sys
import tempfile

import modal

APP_NAME = "fyp-driver-profiler"
R2_SECRET = modal.Secret.from_name("fyp-r2")

# 映像档：版本与研究笔电完全一致，确保 models/style_classifier.joblib 推论零偏差
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "libegl1", "libgles2")
    .pip_install(
        "mediapipe==1.0.1",
        "numpy==2.5.1",
        "pandas==3.0.5",
        "scikit-learn==1.9.0",
        "joblib==1.5.3",
        "boto3",
        "fastapi[standard]",
    )
    .env({"FYP_STORE": "r2", "PYTHONUNBUFFERED": "1", "PYTHONPATH": "/app"})
    .add_local_dir("src", remote_path="/app/src", ignore=["__pycache__", "*.pyc"])
    .add_local_dir("models", remote_path="/app/models")
)

app = modal.App(APP_NAME)

with image.imports():
    from fastapi import HTTPException, Request


def _setup_path():
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")


@app.function(image=image, secrets=[R2_SECRET], cpu=4.0, memory=4096, timeout=1800)
def process_recording(key: str) -> dict:
    """处理 R2 上的一趟录影：下载 → 统一格式 → MediaPipe 抽帧 → 重算该参与者最新报告。"""
    _setup_path()
    from src.cloud_job import Job
    from src.store import open_store

    with tempfile.TemporaryDirectory(prefix="fyp_job_") as work:
        job = Job(open_store("r2"), work)
        return job.process(key)


@app.function(image=image, secrets=[R2_SECRET], cpu=2.0, memory=2048, timeout=300)
def rebuild_report(person: str) -> dict:
    """只用该参与者已缓存的 *_frames.csv 重算报告（更新模型後重跑只需几秒）。"""
    _setup_path()
    from src.cloud_job import Job
    from src.store import open_store

    with tempfile.TemporaryDirectory(prefix="fyp_report_") as work:
        job = Job(open_store("r2"), work)
        return job.report(person)


@app.function(image=image, secrets=[R2_SECRET], cpu=2.0, memory=2048, timeout=600)
def rebuild_all_reports() -> list[dict]:
    """扫描 R2 中 derived/ 下的全部用户，逐一重算最新报告与 data.json。"""
    _setup_path()
    from src.cloud_job import Job
    from src.store import open_store

    store = open_store("r2")
    people = sorted({
        key.split("/")[1]
        for key in store.list("derived/")
        if key.endswith("_frames.csv") and len(key.split("/")) >= 3
    })
    results = []
    for person in people:
        with tempfile.TemporaryDirectory(prefix="fyp_report_") as work:
            job = Job(store, work)
            results.append(job.report(person))
    return results


@app.function(image=image, secrets=[R2_SECRET], cpu=2.0, memory=2048, timeout=300)
def seed_participant(email: str, password: str, trips: list[dict]) -> dict:
    """在 R2 预建/更新账号，把本机 *_frames.csv 写入 derived/<uid>/，并立即生成完整报告与 data.json。

    账号格式与密码杂凑（PBKDF2-SHA256, 100,000 次, 16-byte salt）与 cloud/worker.js 完全一致。
    """
    _setup_path()
    import datetime
    import hashlib
    import json
    import re
    import secrets
    from src.cloud_job import Job
    from src.store import open_store

    norm_email = email.strip().lower()
    if not re.match(r"^[^\s@]+@[^\s@]+\.[^\s@]+$", norm_email):
        raise ValueError(f"invalid email: {email!r}")
    if len(password) < 8:
        raise ValueError("password must be at least 8 characters")

    store = open_store("r2")
    safe_email = re.sub(r"[^a-z0-9@._+-]", "_", norm_email)
    user_key = f"users/{safe_email}.json"
    legacy_key = f"users/{hashlib.sha256(norm_email.encode('utf-8')).hexdigest()}.json"

    existing = None
    for k in (user_key, legacy_key):
        raw = store.get_text(k)
        if raw:
            existing = json.loads(raw)
            break

    if existing and existing.get("uid"):
        uid = str(existing["uid"])
    else:
        base = re.sub(r"[^a-z0-9_-]", "_", norm_email.split("@")[0]).strip("_")[:24] or "driver"
        uid = base if not store.list(f"derived/{base}/") else f"{base[:20]}_{secrets.token_hex(2)}"

    name = (norm_email.split("@")[0].split(".")[0].split("_")[0].split("-")[0] or "driver").capitalize()
    salt = secrets.token_hex(16)
    pw_hash = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), 100000, dklen=32
    ).hex()

    user_obj = {
        "uid": uid,
        "email": norm_email,
        "name": name,
        "salt": salt,
        "hash": pw_hash,
        "created_at": (existing or {}).get(
            "created_at", datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        ),
    }
    store.put_text(user_key, json.dumps(user_obj, indent=2), "application/json")

    uploaded = []
    for item in trips:
        stamp = item["stamp"]
        trip_n = int(item["trip_n"])
        csv_bytes = item["csv_bytes"]
        dest_key = f"derived/{uid}/trips_{uid}_{stamp}_trip{trip_n}_frames.csv"
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tf:
            tf.write(csv_bytes)
            tmp_path = tf.name
        try:
            store.put(tmp_path, dest_key, "text/csv")
        finally:
            os.remove(tmp_path)
        uploaded.append(dest_key)

    with tempfile.TemporaryDirectory(prefix="fyp_seed_") as work:
        job = Job(store, work)
        summary = job.report(uid)

    return {
        "ok": True,
        "email": norm_email,
        "uid": uid,
        "user_key": user_key,
        "trips_uploaded": uploaded,
        "report": summary,
    }


@app.function(image=image, secrets=[R2_SECRET], cpu=0.5, memory=512, timeout=30)
@modal.fastapi_endpoint(method="POST")
def trigger(payload: dict, request: Request) -> dict:
    """供 Cloudflare Worker 在 /api/upload/complete 时呼叫的轻量触发端点。

    验证共用密钥後，立刻把耗时任务丢到背景队列（.spawn）并回传，避免 Worker 逾时。
    请求体：{"key": "beta/P04/20261109-110537_trip1.mp4"}
    或重算报告：{"person": "P04"}
    """
    _setup_path()
    from src.ingest import KEY_RE

    expected = os.environ.get("MODAL_TRIGGER_SECRET", "")
    given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if not expected or not hmac.compare_digest(given, expected):
        raise HTTPException(status_code=401, detail="unauthorized")

    key = str(payload.get("key") or "").strip()
    person = str(payload.get("person") or "").strip()

    if key:
        if not KEY_RE.match(key):
            raise HTTPException(status_code=400, detail=f"invalid recording key: {key}")
        call = process_recording.spawn(key)
        return {"ok": True, "queued": True, "action": "process",
                "key": key, "call_id": call.object_id}

    if person:
        call = rebuild_report.spawn(person)
        return {"ok": True, "queued": True, "action": "report",
                "person": person, "call_id": call.object_id}

    raise HTTPException(status_code=400, detail="provide 'key' or 'person'")


def _load_local_participant_trips(participant_id: str) -> list[dict]:
    """从本机 data/participants.csv 与 data/interim/*_frames.csv 读取该参与者的所有趟次。"""
    import csv
    import datetime
    import re

    p_csv = os.path.join("data", "participants.csv")
    if not os.path.exists(p_csv):
        raise SystemExit(f"找不到 {p_csv}")
    videos = []
    with open(p_csv, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["person"].strip().upper() == participant_id.strip().upper():
                videos.append(row["video"].strip())
    if not videos:
        raise SystemExit(f"在 {p_csv} 里找不到参与者 {participant_id!r}")

    trips = []
    used_stamps = set()
    for idx, stem in enumerate(videos, 1):
        frames_path = os.path.join("data", "interim", f"{stem}_frames.csv")
        if not os.path.exists(frames_path):
            raise SystemExit(f"缺少逐帧缓存：{frames_path}")
        m = re.search(r"(\d{8})[_-](\d{6})", stem)
        if m:
            stamp = f"{m.group(1)}-{m.group(2)}"
        else:
            vid_path = os.path.join("video", f"{stem}.mp4")
            ts = os.path.getmtime(vid_path if os.path.exists(vid_path) else frames_path)
            dt = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
            while dt.strftime("%Y%m%d-%H%M%S") in used_stamps:
                dt += datetime.timedelta(seconds=1)
            stamp = dt.strftime("%Y%m%d-%H%M%S")
        used_stamps.add(stamp)
        with open(frames_path, "rb") as fh:
            trips.append({"stem": stem, "trip_n": idx, "stamp": stamp, "csv_bytes": fh.read()})
    return trips


@app.local_entrypoint()
def main(
    key: str = "",
    person: str = "",
    all_people: bool = False,
    seed: str = "",
    email: str = "",
    password: str = "",
):
    """本机命令列直接触发云端测试或为既有参与者预建账号。"""
    import json

    if seed:
        if not email or not password:
            raise SystemExit(
                '请同时提供 --email 与 --password（至少 8 位），例如：\n'
                '  modal run cloud/modal_app.py --seed P01 --email participant1@gmail.com --password "P@ssw0rd"'
            )
        trips = _load_local_participant_trips(seed)
        print(f"正在把 {seed} 的 {len(trips)} 趟数据导入账号 {email} ...")
        result = seed_participant.remote(email, password, trips)
    elif key:
        result = process_recording.remote(key)
    elif person:
        result = rebuild_report.remote(person)
    elif all_people:
        result = rebuild_all_reports.remote()
    else:
        raise SystemExit(
            "用法：\n"
            "  modal run cloud/modal_app.py --key beta/P04/20261109-110537_trip1.mp4\n"
            "  modal run cloud/modal_app.py --person P04\n"
            "  modal run cloud/modal_app.py --all-people\n"
            '  modal run cloud/modal_app.py --seed P01 --email participant1@gmail.com --password "P@ssw0rd"'
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))

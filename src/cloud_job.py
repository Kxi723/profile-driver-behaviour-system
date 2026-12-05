"""云端後台的核心：处理一趟刚上传的录影，并更新该参与者的报告。

    python -m src.cloud_job process beta/P04/20261109-110537_trip1.mp4
    python -m src.cloud_job report P04
    （加 --store local:<资料夹> 可以在本机用资料夹模拟 R2 来测试）

这支程式与平台无关。不管最後跑在 Cloudflare Containers、Modal 还是别的地方，
平台那一层只负责「录影上传完成时，用录影的 key 呼叫 process」。

process 做的事
    1. 从储存下载录影与 metadata
    2. 统一格式（ingest.normalize），检查结果
    3. Layer 1 逐帧提取（src.extract），把 <stem>_frames.csv 存回储存
       这一步最慢；存回去之後，这趟录影永远不必再提取第二次
    4. 更新报告（下面的 report）
    每一步都把进度写到 status/<P>/<stem>.json，网页靠它显示「分析中 / 完成」

report 做的事（只需要几秒）
    把该参与者所有趟次的 frames 缓存抓下来 → 切窗口算特征（src.features）
    → 用训练好的分类器预测 → 产生 HTML 报告（src.report）→ 存回储存
    所以「继续累积录影」与「产生报告」不冲突：每多一趟，报告就自动重算一次

隔离：全部在一个临时工作区里进行（环境变数 FYP_ROOT），不会读写研究用的 data/。
与研究 pipeline 保持一致：用的是同一份 extract、features、report 程式，
以及 classify.py 训练出来的同一个模型档，没有另外写一套推论逻辑。
"""

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import joblib
import pandas as pd

from . import cues, ingest
from .store import open_store

CODE_ROOT = cues.CODE_ROOT
MODEL_KEY = "models/style_classifier.joblib"
STEM_META_RE = re.compile(r"(\d{8})-(\d{6})_trip(\d+)$")
STYLE_SHORT = {
    "Calm and Reserved": "calm",
    "Vigilant": "vig",
    "Expressive": "exp",
}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _parse_stem_meta(stem, fallback_n):
    m = STEM_META_RE.search(stem)
    if not m:
        return fallback_n, now()
    ymd, hms, n = m.groups()
    iso = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}T{hms[:2]}:{hms[2:4]}:{hms[4:6]}Z"
    return int(n), iso


def _frames_duration_s(frames_csv):
    try:
        df = pd.read_csv(frames_csv, usecols=lambda c: c in ("time_s", "t"))
        col = "time_s" if "time_s" in df.columns else ("t" if "t" in df.columns else None)
        if not col or df.empty:
            return 0.0
        return round(float(df[col].max()), 1)
    except Exception:
        return 0.0


class Job:
    def __init__(self, store, work):
        self.store = store
        self.work = work
        self.env = dict(os.environ, FYP_ROOT=work)
        for sub in ("video", "raw", "data/interim", "data/features", "models", "reports"):
            os.makedirs(os.path.join(work, sub), exist_ok=True)
        # MediaPipe 的两个模型随程式码走；分类器优先用储存里的（重新训练後
        # 上传新模型即可，不必重建映像档），没有才用程式码里附带的那份
        for name in ("face_landmarker.task", "pose_landmarker_lite.task"):
            shutil.copyfile(os.path.join(CODE_ROOT, "models", name),
                            os.path.join(work, "models", name))
        self.model_path = os.path.join(work, "models", "style_classifier.joblib")
        if store.exists(MODEL_KEY):
            store.get(MODEL_KEY, self.model_path)
        else:
            shutil.copyfile(os.path.join(CODE_ROOT, "models", "style_classifier.joblib"),
                            self.model_path)

    def run(self, *args):
        """在工作区里执行 pipeline 的一个模组，回传 stdout，失败就丢例外。"""
        p = subprocess.run([sys.executable, "-m", *args], cwd=CODE_ROOT,
                           env=self.env, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"{args[0]} failed: {(p.stderr or p.stdout)[-800:]}")
        return p.stdout

    # ------------------------------------------------------------------
    def process(self, key):
        person, stem = ingest.parse_key(key)
        status_key = f"status/{person}/{stem}.json"
        status = {"key": key, "person": person, "trip": stem,
                  "state": "processing", "started_at": now(), "timings_s": {}}

        def step(name):
            status["step"] = name
            status["updated_at"] = now()
            self.store.put_text(status_key, json.dumps(status, indent=2),
                                "application/json")
            return time.monotonic()

        try:
            t = step("download")
            raw = os.path.join(self.work, "raw", os.path.basename(key))
            self.store.get(key, raw)
            meta = json.loads(
                self.store.get_text(re.sub(r"\.(webm|mp4)$", ".json", key)) or "{}")
            status["timings_s"]["download"] = round(time.monotonic() - t, 1)

            t = step("normalize")
            video = os.path.join(self.work, "video", f"{stem}.mp4")
            ingest.normalize(raw, video, preset="veryfast")
            status["warnings"] = ingest.verify(video, meta.get("duration_s"))
            status["duration_s"] = round(
                float(ingest.probe(video)["format"]["duration"]), 1)
            os.remove(raw)
            status["timings_s"]["normalize"] = round(time.monotonic() - t, 1)

            t = step("extract")
            out = self.run("src.extract", "--video", video, "--budget", "1e9")
            if "COMPLETE" not in out and "PROGRESS 100" not in out:
                raise RuntimeError(f"extract did not finish: {out.strip()[-200:]}")
            frames = os.path.join(self.work, "data", "interim", f"{stem}_frames.csv")
            self.store.put(frames, f"derived/{person}/{stem}_frames.csv", "text/csv")
            os.remove(video)
            status["timings_s"]["extract"] = round(time.monotonic() - t, 1)

            t = step("report")
            status["report"] = self.report(person)
            status["timings_s"]["report"] = round(time.monotonic() - t, 1)

            status["state"] = "done"
            step("done")
        except Exception as e:
            status["state"] = "failed"
            status["error"] = str(e)[-1000:]
            step(status.get("step", "unknown"))
            raise
        return status

    def _lookup_display_name(self, person):
        """从 R2 的 metadata 或 users/ 找该用户的 email，供 HTML 报告直观显示。"""
        try:
            for key in self.store.list(f"trips/{person}/"):
                if key.endswith(".json"):
                    meta = json.loads(self.store.get_text(key) or "{}")
                    if meta.get("email"):
                        return str(meta["email"])
            for key in self.store.list("users/"):
                if key.endswith(".json"):
                    u = json.loads(self.store.get_text(key) or "{}")
                    if u.get("uid") == person and u.get("email"):
                        return str(u["email"])
        except Exception:
            pass
        return person

    # ------------------------------------------------------------------
    def report(self, person):
        """用该参与者目前所有已提取的趟次重算报告，回传摘要。"""
        interim = os.path.join(self.work, "data", "interim")
        stems = []
        for key in self.store.list(f"derived/{person}/"):
            if not key.endswith("_frames.csv"):
                continue
            name = os.path.basename(key)
            if not os.path.exists(os.path.join(interim, name)):
                self.store.get(key, os.path.join(interim, name))
            stems.append(name.replace("_frames.csv", ""))
        if not stems:
            empty_summary = {"person": person, "trips": [], "n_trips": 0,
                             "n_windows": 0, "generated_at": now()}
            empty_data = {"person": person, "generated_at": empty_summary["generated_at"],
                          "has_html_report": False, "trips": []}
            self.store.put_text(f"reports/{person}/summary.json",
                                json.dumps(empty_summary, indent=2), "application/json")
            self.store.put_text(f"reports/{person}/data.json",
                                json.dumps(empty_data, indent=2), "application/json")
            return empty_summary
        stems = sorted(stems)
        with open(os.path.join(self.work, "data", "participants.csv"), "w",
                  encoding="utf-8", newline="") as fh:
            fh.write("video,person\n" + "".join(f"{s},{person}\n" for s in stems))

        # 网页录影器已有引导对齐与 7 秒倒计时，倒计时结束即视为准备好，开头不裁切、仅结尾裁 10 秒
        self.run("src.features", "--trim-start", "0", "--trim-end", "10")
        windows_path = os.path.join(self.work, "data", "features", "windows.csv")
        try:
            windows = pd.read_csv(windows_path)
        except pd.errors.EmptyDataError:
            windows = pd.DataFrame()

        summary = {"person": person, "trips": stems, "n_trips": len(stems),
                   "n_windows": int(len(windows)), "generated_at": now()}
        pred = pd.DataFrame()
        has_html = False
        if windows.empty:
            # 录影太短：裁掉头尾各 45 秒後，凑不出一个 60 秒的窗口
            summary["note"] = "recordings too short to analyse yet"
        else:
            bundle = joblib.load(self.model_path)
            if bundle.get("mode") == "v11_dual":
                from .classify import combine_dual_predictions, score_model
                pe = score_model(bundle["expressive"]["model"],
                                 windows[bundle["expressive"]["features"]])
                pv = score_model(bundle["vigilant"]["model"],
                                 windows[bundle["vigilant"]["features"]])
                te = float(bundle["expressive"].get("threshold", 0.5))
                tv = float(bundle["vigilant"].get("threshold", 0.5))
                styles, confs = combine_dual_predictions(pe, pv, te, tv)
                pred = pd.DataFrame({
                    "video": windows.video,
                    "window": windows.window,
                    "style": styles,
                    "both": (pe >= te) & (pv >= tv),
                    "confidence": confs,
                    "prob_expressive": pe.round(3),
                    "prob_vigilant": pv.round(3),
                    "label_source": bundle.get("label_source", "human_v11"),
                })
            else:
                proba = bundle["model"].predict_proba(windows[bundle["features"]])
                classes = bundle["model"].classes_
                pred = pd.DataFrame({"video": windows.video, "window": windows.window,
                                     "style": classes[proba.argmax(1)],
                                     "both": False,
                                     "confidence": proba.max(1).round(3),
                                     "prob_expressive": 0.0,
                                     "prob_vigilant": 0.0,
                                     "label_source": bundle.get("label_source", "human")})
            pred.to_csv(os.path.join(self.work, "data", "features", "predictions.csv"),
                        index=False)

            out_dir = os.path.join(self.work, "reports")
            display_name = self._lookup_display_name(person)
            self.run("src.report", "--person", person, "--name", display_name, "--out", out_dir)
            html_path = max((os.path.join(out_dir, f) for f in os.listdir(out_dir)),
                            key=os.path.getmtime)
            html_type = "text/html; charset=utf-8"
            self.store.put(html_path, f"reports/{person}/latest.html", html_type)
            self.store.put(html_path, f"reports/{person}/{os.path.basename(html_path)}",
                           html_type)
            has_html = True

            shares = pred["style"].value_counts(normalize=True)
            summary.update({
                "dominant_style": shares.idxmax(),
                "style_share": {k: round(float(v), 3) for k, v in shares.items()},
                "minutes_analysed": round(float(
                    (windows.groupby("video").t_end.max()
                     - windows.groupby("video").t_start.min()).sum() / 60), 1),
                "label_source": bundle.get("label_source", "human"),
                "report_key": f"reports/{person}/latest.html"})

        # 为 ui/app.html 产生结构化资料（每趟窗口风格、双触发标记与五项 cues）
        pred_cols = [c for c in ("video", "window", "style", "both", "confidence", "prob_expressive", "prob_vigilant") if c in pred.columns]
        merged = (windows.merge(pred[pred_cols], on=["video", "window"], how="left")
                  if not windows.empty and not pred.empty else pd.DataFrame())
        trips_data = []
        for idx, stem in enumerate(stems, 1):
            trip_n, recorded_at = _parse_stem_meta(stem, idx)
            dur_s = _frames_duration_s(os.path.join(interim, f"{stem}_frames.csv"))
            sub = merged[merged["video"] == stem].sort_values("window") if not merged.empty else pd.DataFrame()
            if sub.empty:
                trips_data.append({
                    "stem": stem,
                    "n": trip_n,
                    "recorded_at": recorded_at,
                    "duration_s": dur_s,
                    "status": "short",
                    "windows": [],
                })
                continue
            win_list = []
            for _, r in sub.iterrows():
                talk_ratio = (float(r["mar_gated_04"]) if "mar_gated_04" in r and pd.notna(r["mar_gated_04"])
                              else float(r["jaw_active_ratio"]) if "jaw_active_ratio" in r else float(r.get("mar_active_ratio", 0.0)))
                mirror_rate = (float(r["mirror_total_rate"]) if "mirror_total_rate" in r
                               else float(r.get("mirror_left_rate", 0.0)) + float(r.get("mirror_right_rate", 0.0)))
                is_both = bool(r["both"]) if "both" in r and pd.notna(r["both"]) else False
                w_style = "both" if is_both else STYLE_SHORT.get(str(r["style"]), "calm")
                is_fatigue = bool(int(r.get("fatigue", 0) or 0))
                fat_detail = str(r.get("fatigue_detail", "")) if pd.notna(r.get("fatigue_detail", "")) else ""
                win_list.append({
                    "i": int(r["window"]),
                    "t_start": round(float(r["t_start"]), 1),
                    "t_end": round(float(r["t_end"]), 1),
                    "style": w_style,
                    "both": is_both,
                    "fatigue": is_fatigue,
                    "fatigue_detail": fat_detail,
                    "confidence": round(float(r["confidence"]), 3),
                    "prob_e": round(float(r["prob_expressive"]), 3) if "prob_expressive" in r and pd.notna(r["prob_expressive"]) else None,
                    "prob_v": round(float(r["prob_vigilant"]), 3) if "prob_vigilant" in r and pd.notna(r["prob_vigilant"]) else None,
                    "cues": {
                        "talk": round(talk_ratio * 100.0, 1),
                        "mirror": round(mirror_rate, 2),
                        "head": round(float(r.get("head_yaw_std", 0.0)), 2),
                        "expr": round(float(r.get("expr_mean", 0.0)), 4),
                        "body": round(float(r.get("body_mean", 0.0)), 4),
                    },
                })
            trips_data.append({
                "stem": stem,
                "n": trip_n,
                "recorded_at": recorded_at,
                "duration_s": dur_s,
                "status": "done",
                "windows": win_list,
            })

        ui_data = {
            "person": person,
            "generated_at": summary["generated_at"],
            "has_html_report": has_html,
            "dominant_style": summary.get("dominant_style"),
            "style_share": summary.get("style_share", {}),
            "trips": trips_data,
        }
        self.store.put_text(f"reports/{person}/data.json",
                            json.dumps(ui_data, indent=2), "application/json")
        self.store.put_text(f"reports/{person}/summary.json",
                            json.dumps(summary, indent=2), "application/json")
        return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["process", "report"])
    parser.add_argument("target", help="recording key for process, "
                                       "participant code for report")
    parser.add_argument("--store", default=None,
                        help="'r2' or 'local:<folder>', default from FYP_STORE")
    parser.add_argument("--work", default=None,
                        help="workspace folder, default is a fresh temp folder")
    args = parser.parse_args()

    work = args.work or tempfile.mkdtemp(prefix="fyp_job_")
    job = Job(open_store(args.store), os.path.abspath(work))
    if args.command == "process":
        result = job.process(args.target)
    else:
        result = job.report(args.target)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""物件储存的薄封装：同一套介面，底下可以是 Cloudflare R2，也可以是本机资料夹。

    open_store("local:C:/some/folder")   本机资料夹，目录结构与 R2 的 key 一样，测试用
    open_store("r2")                     R2（S3 相容 API），金钥从环境变数读
    open_store()                         读环境变数 FYP_STORE，没设就当作 "r2"

R2 需要的环境变数（金钥绝对不要写进程式码或贴进聊天）：
    R2_ACCOUNT_ID  R2_ACCESS_KEY_ID  R2_SECRET_ACCESS_KEY  R2_BUCKET

bucket 里的路径约定
    beta/<P>/<stamp>_trip<N>.<mp4|webm> + .json   手机上传的原始录影（Worker 写入）
    derived/<P>/<stem>_frames.csv                  Layer 1 逐帧缓存（cloud_job 写入）
    status/<P>/<stem>.json                         单趟处理状态
    reports/<P>/latest.html, summary.json          该参与者最新的报告
    models/style_classifier.joblib                 训练好的分类器（可选，没有就用映像档内建的）
"""

import os
import shutil


class LocalStore:
    def __init__(self, root):
        self.root = os.path.abspath(root)

    def _path(self, key):
        return os.path.join(self.root, *key.split("/"))

    def exists(self, key):
        return os.path.isfile(self._path(key))

    def get(self, key, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        shutil.copyfile(self._path(key), path)

    def put(self, path, key, content_type=None):
        dst = self._path(key)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(path, dst)

    def get_text(self, key):
        if not self.exists(key):
            return None
        with open(self._path(key), encoding="utf-8-sig") as fh:
            return fh.read()

    def put_text(self, key, text, content_type=None):
        dst = self._path(key)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(text)

    def list(self, prefix):
        base = self._path(prefix.rstrip("/"))
        keys = []
        for folder, _, files in os.walk(base):
            for name in files:
                full = os.path.join(folder, name)
                keys.append(os.path.relpath(full, self.root).replace(os.sep, "/"))
        return sorted(keys)


class R2Store:
    def __init__(self):
        try:
            import boto3
        except ImportError:
            raise SystemExit("R2 store needs boto3: pip install boto3")
        missing = [k for k in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID",
                               "R2_SECRET_ACCESS_KEY", "R2_BUCKET")
                   if not os.environ.get(k)]
        if missing:
            raise SystemExit(f"missing environment variables: {', '.join(missing)}")
        self.bucket = os.environ["R2_BUCKET"]
        self.s3 = boto3.client(
            "s3",
            endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
            aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
            region_name="auto")

    def exists(self, key):
        from botocore.exceptions import ClientError
        try:
            self.s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError:
            return False

    def get(self, key, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.s3.download_file(self.bucket, key, path)

    def put(self, path, key, content_type=None):
        extra = {"ContentType": content_type} if content_type else None
        self.s3.upload_file(path, self.bucket, key, ExtraArgs=extra)

    def get_text(self, key):
        if not self.exists(key):
            return None
        body = self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        return body.decode("utf-8")

    def put_text(self, key, text, content_type=None):
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=text.encode("utf-8"),
                           ContentType=content_type or "text/plain; charset=utf-8")

    def list(self, prefix):
        keys = []
        pages = self.s3.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix)
        for page in pages:
            keys += [o["Key"] for o in page.get("Contents", [])]
        return sorted(keys)


def open_store(spec=None):
    spec = spec or os.environ.get("FYP_STORE") or "r2"
    if spec.startswith("local:"):
        return LocalStore(spec[len("local:"):])
    if spec == "r2":
        return R2Store()
    raise SystemExit(f"unknown store {spec!r}, use 'r2' or 'local:<folder>'")

/**
 * FYP Test Recorder upload Worker (Cloudflare Workers, ES module syntax).
 *
 * 单一档案，没有任何 npm 依赖，可以直接贴进 Cloudflare dashboard 的 Worker 编辑器。
 *
 * 需要的设定（Worker → Settings）：
 *   BUCKET           R2 bucket binding（Bindings → R2 bucket，变数名称必须是 BUCKET）
 *   INVITE_CODES     Secret，JSON：{"邀请码": "参与者代号", ...}，例如 {"K7Q2-MX": "P02"}
 *   ALLOWED_ORIGINS  Variable，逗号分隔，例如 "https://test.example.com"
 *
 * 前端把影片分块 PUT 到这个 Worker，Worker 用 R2 binding 写进 R2 multipart upload。
 * 整个系统不需要 R2 API token，前端也不会出现任何金钥。
 *
 * API（全部需要 header X-Invite-Code）：
 *   POST /api/session          验证邀请码，回传 {participant}
 *   POST /api/upload/create    {trip, stamp, ext}             → {key, uploadId}
 *   PUT  /api/upload/part?key=&uploadId=&partNumber=  body=bytes → {partNumber, etag}
 *   POST /api/upload/complete  {key, uploadId, parts, metadata} → {ok, key, size}
 *   POST /api/upload/abort     {key, uploadId}
 *   GET  /api/health           不需要邀请码
 */

const MAX_PART_BYTES = 95 * 1024 * 1024; // Workers 免费方案 request body 上限 100 MB
const MAX_JSON_BYTES = 256 * 1024;
const FAIL_LIMIT = 10; // 同一 IP 在 FAIL_WINDOW_MS 内最多错几次邀请码
const FAIL_WINDOW_MS = 15 * 60 * 1000;

const STAMP_RE = /^\d{8}-\d{6}$/;
const PARTICIPANT_RE = /^[A-Za-z0-9_-]{1,32}$/;
const KEY_PREFIX = 'beta'; // R2 路径的第一层：<KEY_PREFIX>/<参与者代号>/<时间>_trip<N>.<ext>
const VIDEO_KEY_RE = new RegExp(`^${KEY_PREFIX}/[A-Za-z0-9_-]{1,32}/\\d{8}-\\d{6}_trip[1-3]\\.(webm|mp4)$`);

// 每个 Worker isolate 各自计数，是「尽力而为」的限流；对 3 位参与者的测试版足够。
const failures = new Map();

export default {
  async fetch(request, env) {
    const cors = corsHeaders(request, env);
    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: cors });

    const origin = request.headers.get('Origin');
    if (origin && !cors['Access-Control-Allow-Origin']) {
      return json({ error: 'origin not allowed', code: 'bad_origin' }, 403);
    }

    let res;
    try {
      res = await route(request, env);
    } catch (e) {
      res = json({ error: String((e && e.message) || e), code: 'server_error' }, 500);
    }
    for (const [k, v] of Object.entries(cors)) res.headers.set(k, v);
    return res;
  },
};

async function route(request, env) {
  const url = new URL(request.url);
  const path = url.pathname.replace(/\/+$/, '');
  const method = request.method;

  if (path === '/api/health') return json({ ok: true });
  if (!path.startsWith('/api/')) return json({ error: 'not found' }, 404);
  if (!env.BUCKET) throw new Error('R2 binding BUCKET is not configured');

  const auth = authenticate(request, env);
  if (auth.error) return auth.error;
  const who = auth.participant;

  if (path === '/api/session' && method === 'POST') {
    return json({ participant: who });
  }

  if (path === '/api/upload/create' && method === 'POST') {
    const body = await readJson(request);
    const trip = Number(body.trip);
    const ext = body.ext === 'mp4' ? 'mp4' : body.ext === 'webm' ? 'webm' : null;
    if (![1, 2, 3].includes(trip)) return bad('trip must be 1, 2 or 3');
    if (!STAMP_RE.test(String(body.stamp))) return bad('stamp must be YYYYMMDD-HHMMSS');
    if (!ext) return bad('ext must be webm or mp4');

    const key = `${KEY_PREFIX}/${who}/${body.stamp}_trip${trip}.${ext}`;
    if (await env.BUCKET.head(key)) {
      // 影片已经完整上传过（例如上次 complete 成功但手机没收到回应）
      return json({ error: 'already uploaded', code: 'exists', key }, 409);
    }
    const mpu = await env.BUCKET.createMultipartUpload(key, {
      httpMetadata: { contentType: ext === 'mp4' ? 'video/mp4' : 'video/webm' },
      customMetadata: { participant: who },
    });
    return json({ key: mpu.key, uploadId: mpu.uploadId });
  }

  if (path === '/api/upload/part' && method === 'PUT') {
    const key = url.searchParams.get('key');
    const uploadId = url.searchParams.get('uploadId');
    const partNumber = Number(url.searchParams.get('partNumber'));
    if (!ownsKey(key, who)) return bad('bad key', 403);
    if (!uploadId) return bad('uploadId required');
    if (!Number.isInteger(partNumber) || partNumber < 1 || partNumber > 10000) return bad('bad partNumber');
    const len = Number(request.headers.get('Content-Length'));
    if (!len) return json({ error: 'Content-Length required', code: 'length_required' }, 411);
    if (len > MAX_PART_BYTES) return json({ error: 'part too large', code: 'too_large' }, 413);

    try {
      const mpu = env.BUCKET.resumeMultipartUpload(key, uploadId);
      const part = await mpu.uploadPart(partNumber, request.body);
      return json({ partNumber: part.partNumber, etag: part.etag });
    } catch (e) {
      if (isNoSuchUpload(e)) return json({ error: 'upload expired', code: 'no_such_upload' }, 404);
      throw e;
    }
  }

  if (path === '/api/upload/complete' && method === 'POST') {
    const body = await readJson(request);
    const key = body.key;
    if (!ownsKey(key, who)) return bad('bad key', 403);

    if (body.uploadId) {
      const parts = Array.isArray(body.parts) ? body.parts : [];
      const clean = parts
        .map((p) => ({ partNumber: Number(p.partNumber), etag: String(p.etag || '') }))
        .filter((p) => Number.isInteger(p.partNumber) && p.partNumber >= 1 && p.etag)
        .sort((a, b) => a.partNumber - b.partNumber);
      if (!clean.length) return bad('parts required');
      try {
        await env.BUCKET.resumeMultipartUpload(key, body.uploadId).complete(clean);
      } catch (e) {
        // 重送 complete 时 upload 已不存在，但物件已经在 → 视为成功
        if (!(await env.BUCKET.head(key))) {
          if (isNoSuchUpload(e)) return json({ error: 'upload expired', code: 'no_such_upload' }, 404);
          throw e;
        }
      }
    }

    const obj = await env.BUCKET.head(key);
    if (!obj) return json({ error: 'video not found', code: 'no_such_upload' }, 404);

    const meta = body.metadata && typeof body.metadata === 'object' ? body.metadata : {};
    meta.participant_code = who; // 以伺服器端的对应为准，前端不能冒名
    meta.object_key = key;
    meta.object_size_bytes = obj.size;
    meta.uploaded_at = new Date().toISOString();
    await env.BUCKET.put(key.replace(/\.(webm|mp4)$/, '.json'), JSON.stringify(meta, null, 2), {
      httpMetadata: { contentType: 'application/json' },
    });
    return json({ ok: true, key, size: obj.size });
  }

  if (path === '/api/upload/abort' && method === 'POST') {
    const body = await readJson(request);
    if (!ownsKey(body.key, who)) return bad('bad key', 403);
    try {
      await env.BUCKET.resumeMultipartUpload(body.key, body.uploadId).abort();
    } catch (e) {
      /* 已不存在就算了 */
    }
    return json({ ok: true });
  }

  return json({ error: 'not found' }, 404);
}

function authenticate(request, env) {
  const ip = request.headers.get('CF-Connecting-IP') || 'unknown';
  const now = Date.now();
  let rec = failures.get(ip);
  if (rec && rec.reset <= now) {
    failures.delete(ip);
    rec = null;
  }
  if (rec && rec.n >= FAIL_LIMIT) {
    return { error: json({ error: 'too many attempts', code: 'rate_limited' }, 429) };
  }

  let map;
  try {
    map = JSON.parse(env.INVITE_CODES || '{}');
  } catch (e) {
    throw new Error('INVITE_CODES is not valid JSON');
  }
  const given = normCode(request.headers.get('X-Invite-Code'));
  let participant = null;
  if (given) {
    for (const [code, p] of Object.entries(map)) {
      if (normCode(code) === given) participant = String(p);
    }
  }
  if (!participant || !PARTICIPANT_RE.test(participant)) {
    const r = rec || { n: 0, reset: now + FAIL_WINDOW_MS };
    r.n += 1;
    failures.set(ip, r);
    return { error: json({ error: 'invalid invite code', code: 'bad_code' }, 401) };
  }
  return { participant };
}

function normCode(s) {
  return String(s || '').trim().toUpperCase();
}

function ownsKey(key, who) {
  return typeof key === 'string' && VIDEO_KEY_RE.test(key) && key.startsWith(`${KEY_PREFIX}/${who}/`);
}

function isNoSuchUpload(e) {
  return /NoSuchUpload|does not exist|not found|10024/i.test(String((e && e.message) || e));
}

async function readJson(request) {
  const text = await request.text();
  if (text.length > MAX_JSON_BYTES) throw new Error('request body too large');
  try {
    return text ? JSON.parse(text) : {};
  } catch (e) {
    throw new Error('invalid JSON body');
  }
}

function corsHeaders(request, env) {
  const origin = request.headers.get('Origin');
  const allowed = String(env.ALLOWED_ORIGINS || '')
    .split(',')
    .map((s) => s.trim().replace(/\/+$/, ''))
    .filter(Boolean);
  const h = {
    'Access-Control-Allow-Methods': 'GET, POST, PUT, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, X-Invite-Code',
    'Access-Control-Max-Age': '86400',
    Vary: 'Origin',
  };
  if (origin && allowed.includes(origin)) h['Access-Control-Allow-Origin'] = origin;
  return h;
}

function json(obj, status = 200) {
  return new Response(JSON.stringify(obj), {
    status,
    headers: { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' },
  });
}

function bad(msg, status = 400) {
  return json({ error: msg, code: 'bad_request' }, status);
}

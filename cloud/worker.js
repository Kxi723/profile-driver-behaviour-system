/**
 * nilai production API Worker (Cloudflare Workers, ES module syntax).
 *
 * 单一档案、零 npm 依赖，可直接贴进 Cloudflare Dashboard 的 Worker 编辑器部署。
 * 与 send_video/worker/worker.js 完全独立，不影响旧的 beta 测试收集器。
 *
 * 需要在 Worker → Settings 配置：
 *   BUCKET                 R2 bucket binding（变数名必须是 BUCKET）
 *   AUTH_SECRET            Secret，长随机字串（用于签发登录 Bearer Token）
 *   ALLOWED_ORIGINS        Variable，逗号分隔允许的前端网域，如 "https://nilai.app,http://localhost:8080"
 *   MODAL_TRIGGER_URL      Variable，modal deploy cloud/modal_app.py 产生的 trigger URL
 *   MODAL_TRIGGER_SECRET   Secret，与 Modal fyp-r2 里的 MODAL_TRIGGER_SECRET 一致
 *
 * R2 资料结构：
 *   users/<email>.json                          账号资料（PBKDF2-SHA256 密码杂凑，相容旧版 hash 档名）
 *   trips/<uid>/<YYYYMMDD-HHMMSS>_trip<N>.<ext> 原始无声录影 + 同名 .json metadata
 *   derived/<uid>/<stem>_frames.csv             Modal 抽取的 10Hz 逐帧特征
 *   status/<uid>/<stem>.json                    处理进度（queued / processing / done / failed）
 *   reports/<uid>/data.json                     喂给 ui/app.html 的结构化结果
 *   reports/<uid>/latest.html                   完整可列印 HTML 报告
 *   reports/<uid>/summary.json                  报告摘要
 */

const MAX_PART_BYTES = 95 * 1024 * 1024;
const MAX_JSON_BYTES = 256 * 1024;
const TOKEN_TTL_S = 30 * 24 * 3600; // 30 天
const FAIL_LIMIT = 20;
const FAIL_WINDOW_MS = 15 * 60 * 1000;

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const STAMP_RE = /^\d{8}-\d{6}$/;
const VIDEO_KEY_RE = /^trips\/([A-Za-z0-9_-]{1,32})\/(\d{8}-\d{6})_trip(\d+)\.(webm|mp4)$/;
const STEM_RE = /^(trips|beta)_([A-Za-z0-9_-]{1,32})_(\d{8}-\d{6})_trip(\d+)$/;

const failures = new Map();

export default {
  async fetch(request, env, ctx) {
    const cors = corsHeaders(request, env);
    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: cors });

    const origin = request.headers.get('Origin');
    if (origin && !cors['Access-Control-Allow-Origin']) {
      return json({ error: 'origin not allowed', code: 'bad_origin' }, 403);
    }

    let res;
    try {
      res = await route(request, env, ctx);
    } catch (e) {
      res = json({ error: String((e && e.message) || e), code: 'server_error' }, 500);
    }
    for (const [k, v] of Object.entries(cors)) res.headers.set(k, v);
    return res;
  },
};

async function route(request, env, ctx) {
  const url = new URL(request.url);
  const path = url.pathname.replace(/\/+$/, '');
  const method = request.method;

  if (path === '/api/health') {
    return json({ ok: true, modalConfigured: Boolean(env.MODAL_TRIGGER_URL && env.MODAL_TRIGGER_SECRET) });
  }
  if (!path.startsWith('/api/')) return json({ error: 'not found' }, 404);
  if (!env.BUCKET) throw new Error('R2 binding BUCKET is not configured');
  if (!env.AUTH_SECRET) throw new Error('AUTH_SECRET is not configured');

  // ---------- 公开认证接口 ----------
  if (path === '/api/auth/check' && method === 'POST') {
    const rl = checkRateLimit(request);
    if (rl) return rl;
    const body = await readJson(request);
    const email = normEmail(body.email);
    if (!EMAIL_RE.test(email)) return bad('Enter a valid email address.');
    const found = await findUser(env.BUCKET, email);
    return json({ exists: Boolean(found) });
  }

  if (path === '/api/auth/register' && method === 'POST') {
    const rl = checkRateLimit(request);
    if (rl) return rl;
    const body = await readJson(request);
    const email = normEmail(body.email);
    const password = String(body.password || '');
    if (!EMAIL_RE.test(email)) return bad('Enter a valid email address.');
    if (password.length < 8) return bad('Use a password of at least 8 characters.');

    if (await findUser(env.BUCKET, email)) {
      return json({ ok: false, error: 'An account with this email already exists.' }, 409);
    }

    const uid = await makeReadableUid(env.BUCKET, email);
    const salt = randomHex(16);
    const hash = await hashPassword(password, salt);
    const name = displayNameFromEmail(email);
    const userObj = {
      uid,
      email,
      name,
      salt,
      hash,
      created_at: new Date().toISOString(),
    };
    await env.BUCKET.put(userKeyFor(email), JSON.stringify(userObj, null, 2), {
      httpMetadata: { contentType: 'application/json' },
    });

    const user = { uid, email, name };
    const token = await signToken(user, env.AUTH_SECRET);
    return json({ ok: true, token, user }, 201);
  }

  if (path === '/api/auth/login' && method === 'POST') {
    const rl = checkRateLimit(request);
    if (rl) return rl;
    const body = await readJson(request);
    const email = normEmail(body.email);
    const password = String(body.password || '');
    if (!EMAIL_RE.test(email) || !password) return bad('Email and password required.');

    const found = await findUser(env.BUCKET, email);
    if (!found) {
      recordFailure(request);
      return json({ ok: false, error: 'Wrong email or password.' }, 401);
    }
    const stored = found.data;
    const expected = await hashPassword(password, stored.salt);
    if (!timingSafeEqual(expected, stored.hash)) {
      recordFailure(request);
      return json({ ok: false, error: 'Wrong password. Try again.' }, 401);
    }

    // 若是旧版 SHA-256 乱码档名，登入时自动迁移成可读的 users/<email>.json
    const readableKey = userKeyFor(email);
    if (found.key !== readableKey) {
      await env.BUCKET.put(readableKey, JSON.stringify(stored, null, 2), {
        httpMetadata: { contentType: 'application/json' },
      });
      await env.BUCKET.delete(found.key).catch(() => {});
    }

    const user = { uid: stored.uid, email: stored.email, name: stored.name || displayNameFromEmail(stored.email) };
    const token = await signToken(user, env.AUTH_SECRET);
    return json({ ok: true, token, user });
  }

  // ---------- 以下全部需要 Bearer Token ----------
  const auth = await verifyAuth(request, env.AUTH_SECRET);
  if (auth.error) return auth.error;
  const user = auth.user;
  const uid = user.uid;

  if (path === '/api/me' && method === 'GET') {
    return json({ user });
  }

  // ---------- 行程与报告读取 ----------
  if (path === '/api/trips' && method === 'GET') {
    const [dataObj, htmlHead, statusKeys] = await Promise.all([
      env.BUCKET.get(`reports/${uid}/data.json`),
      env.BUCKET.head(`reports/${uid}/latest.html`),
      listAllKeys(env.BUCKET, `status/${uid}/`),
    ]);

    const data = dataObj ? await dataObj.json() : { trips: [], dominant_style: null, style_share: {}, generated_at: null };
    const byStem = new Map();
    for (const t of data.trips || []) {
      byStem.set(t.stem, t);
    }

    // 合并 status/<uid>/*.json，让 queued / processing / failed 的行程立刻出现在清单里
    const statusObjs = await Promise.all(
      statusKeys.filter((k) => k.endsWith('.json')).map((k) => env.BUCKET.get(k).then((o) => (o ? o.json() : null)))
    );
    for (const st of statusObjs) {
      if (!st || !st.trip) continue;
      const stem = st.trip;
      const existing = byStem.get(stem);
      if (existing && (existing.status === 'done' || existing.status === 'short')) {
        // 已有完整分析结果，但若 status 明确是重新处理中则覆盖
        if (st.state !== 'processing' && st.state !== 'queued') continue;
      }
      const parsed = parseStem(stem);
      byStem.set(stem, {
        stem,
        n: Number(st.trip_n || parsed.n || 1),
        recorded_at: st.recorded_at || parsed.recorded_at || st.started_at || new Date().toISOString(),
        duration_s: Number(st.duration_s || 0),
        status: st.state === 'failed' ? 'failed' : st.state === 'done' ? 'short' : 'processing',
        step: st.step || (st.state === 'queued' ? 'queued' : 'extract'),
        error: st.error || null,
        windows: [],
      });
    }

    const trips = Array.from(byStem.values()).sort((a, b) => (a.n || 0) - (b.n || 0));
    return json({
      user,
      profile: {
        dominant_style: data.dominant_style || null,
        style_share: data.style_share || {},
        generated_at: data.generated_at || null,
      },
      trips,
      hasHtmlReport: Boolean(htmlHead),
    });
  }

  if (path === '/api/report/html' && method === 'GET') {
    const obj = await env.BUCKET.get(`reports/${uid}/latest.html`);
    if (!obj) return json({ error: 'Report not ready yet', code: 'not_found' }, 404);
    let html = await obj.text();
    // 仅当旧版报告里还显示 uid（尚未写入 email）时，才把 uid 替换成直观的 email
    if (user.email && uid && uid !== user.email) {
      const safeEmail = user.email.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
      if (!html.toLowerCase().includes(safeEmail.toLowerCase())) {
        html = html.split(uid).join(safeEmail).split(uid.toUpperCase()).join(safeEmail);
      }
    }
    return new Response(html, {
      status: 200,
      headers: { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' },
    });
  }

  // ---------- 删除单趟行程 ----------
  if (path.startsWith('/api/trips/') && method === 'DELETE') {
    const stem = decodeURIComponent(path.slice('/api/trips/'.length));
    const m = STEM_RE.exec(stem);
    if (!m || m[2] !== uid) return bad('invalid trip stem', 403);
    const [, prefix, , stamp, tripN] = m;

    const toDelete = [
      `derived/${uid}/${stem}_frames.csv`,
      `status/${uid}/${stem}.json`,
      `${prefix}/${uid}/${stamp}_trip${tripN}.mp4`,
      `${prefix}/${uid}/${stamp}_trip${tripN}.webm`,
      `${prefix}/${uid}/${stamp}_trip${tripN}.json`,
    ];
    await Promise.all(toDelete.map((k) => env.BUCKET.delete(k).catch(() => {})));

    // 触发 Modal 重算该用户剩余行程的报告
    if (ctx && ctx.waitUntil) {
      ctx.waitUntil(triggerModal(env, { person: uid }).catch(() => {}));
    } else {
      await triggerModal(env, { person: uid }).catch(() => {});
    }
    return json({ ok: true, deleted: stem });
  }

  // ---------- 删除整个账户与所有资料 ----------
  if (path === '/api/account' && method === 'DELETE') {
    const prefixes = [`trips/${uid}/`, `derived/${uid}/`, `status/${uid}/`, `reports/${uid}/`];
    const allKeys = [];
    for (const p of prefixes) {
      const ks = await listAllKeys(env.BUCKET, p);
      allKeys.push(...ks);
    }
    allKeys.push(userKeyFor(user.email), await legacyUserKeyFor(user.email));
    for (let i = 0; i < allKeys.length; i += 100) {
      await env.BUCKET.delete(allKeys.slice(i, i + 100));
    }
    return json({ ok: true, deletedCount: allKeys.length });
  }

  // ---------- 分块上传录影 ----------
  if (path === '/api/upload/create' && method === 'POST') {
    const body = await readJson(request);
    const trip = Number(body.trip);
    const ext = body.ext === 'mp4' ? 'mp4' : body.ext === 'webm' ? 'webm' : null;
    if (!Number.isInteger(trip) || trip < 1 || trip > 9999) return bad('trip must be a positive integer');
    if (!STAMP_RE.test(String(body.stamp))) return bad('stamp must be YYYYMMDD-HHMMSS');
    if (!ext) return bad('ext must be webm or mp4');

    const key = `trips/${uid}/${body.stamp}_trip${trip}.${ext}`;
    if (await env.BUCKET.head(key)) {
      return json({ error: 'already uploaded', code: 'exists', key }, 409);
    }
    const mpu = await env.BUCKET.createMultipartUpload(key, {
      httpMetadata: { contentType: ext === 'mp4' ? 'video/mp4' : 'video/webm' },
      customMetadata: { participant: uid },
    });
    return json({ key: mpu.key, uploadId: mpu.uploadId });
  }

  if (path === '/api/upload/part' && method === 'PUT') {
    const key = url.searchParams.get('key');
    const uploadId = url.searchParams.get('uploadId');
    const partNumber = Number(url.searchParams.get('partNumber'));
    if (!ownsKey(key, uid)) return bad('bad key', 403);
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
    if (!ownsKey(key, uid)) return bad('bad key', 403);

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
        if (!(await env.BUCKET.head(key))) {
          if (isNoSuchUpload(e)) return json({ error: 'upload expired', code: 'no_such_upload' }, 404);
          throw e;
        }
      }
    }

    const obj = await env.BUCKET.head(key);
    if (!obj) return json({ error: 'video not found', code: 'no_such_upload' }, 404);

    const m = VIDEO_KEY_RE.exec(key);
    const [, , stamp, tripN] = m;
    const stem = `trips_${uid}_${stamp}_trip${tripN}`;
    const nowIso = new Date().toISOString();

    const meta = body.metadata && typeof body.metadata === 'object' ? body.metadata : {};
    meta.participant_code = uid;
    meta.email = user.email;
    meta.object_key = key;
    meta.object_size_bytes = obj.size;
    meta.uploaded_at = nowIso;
    await env.BUCKET.put(key.replace(/\.(webm|mp4)$/, '.json'), JSON.stringify(meta, null, 2), {
      httpMetadata: { contentType: 'application/json' },
    });

    // 先写初始状态档，让前端立刻看到 Analysing
    const initialStatus = {
      key,
      person: uid,
      trip: stem,
      trip_n: Number(tripN),
      recorded_at: meta.recorded_at || parseStem(stem).recorded_at,
      duration_s: Number(meta.duration_s || 0),
      state: 'processing',
      step: 'queued',
      started_at: nowIso,
      updated_at: nowIso,
    };
    await env.BUCKET.put(`status/${uid}/${stem}.json`, JSON.stringify(initialStatus, null, 2), {
      httpMetadata: { contentType: 'application/json' },
    });

    // 触发 Modal 云端任务（.spawn 很快回传）
    const trig = await triggerModal(env, { key });
    return json({
      ok: true,
      key,
      stem,
      size: obj.size,
      triggered: trig.ok,
      triggerError: trig.error || null,
    });
  }

  if (path === '/api/upload/abort' && method === 'POST') {
    const body = await readJson(request);
    if (!ownsKey(body.key, uid)) return bad('bad key', 403);
    try {
      await env.BUCKET.resumeMultipartUpload(body.key, body.uploadId).abort();
    } catch (e) {}
    return json({ ok: true });
  }

  return json({ error: 'not found' }, 404);
}

// ---------- Modal 触发 ----------
async function triggerModal(env, payload) {
  if (!env.MODAL_TRIGGER_URL || !env.MODAL_TRIGGER_SECRET) {
    return { ok: false, error: 'Modal trigger not configured' };
  }
  try {
    const res = await fetch(env.MODAL_TRIGGER_URL, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${env.MODAL_TRIGGER_SECRET}`,
      },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const txt = await res.text().catch(() => '');
      return { ok: false, error: `Modal HTTP ${res.status}: ${txt.slice(0, 200)}` };
    }
    return { ok: true };
  } catch (e) {
    return { ok: false, error: String((e && e.message) || e) };
  }
}

// ---------- Crypto & Auth 辅助 ----------
async function sha256Hex(str) {
  const buf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(str));
  return bytesToHex(new Uint8Array(buf));
}

function userKeyFor(email) {
  const safe = normEmail(email).replace(/[^a-z0-9@._+-]/g, '_');
  return `users/${safe}.json`;
}

async function legacyUserKeyFor(email) {
  return `users/${await sha256Hex(normEmail(email))}.json`;
}

async function findUser(bucket, email) {
  const key = userKeyFor(email);
  let obj = await bucket.get(key);
  if (obj) return { key, data: await obj.json() };
  const oldKey = await legacyUserKeyFor(email);
  obj = await bucket.get(oldKey);
  if (obj) return { key: oldKey, data: await obj.json() };
  return null;
}

async function makeReadableUid(bucket, email) {
  const base = normEmail(email).split('@')[0].replace(/[^a-z0-9_-]/g, '_').replace(/^_+|_+$/g, '').slice(0, 24) || 'driver';
  const existing = await bucket.list({ prefix: `trips/${base}/`, limit: 1 });
  const existingRep = await bucket.list({ prefix: `reports/${base}/`, limit: 1 });
  if (!existing.objects.length && !existingRep.objects.length) return base;
  return `${base.slice(0, 20)}_${randomHex(2)}`;
}

async function hashPassword(password, saltHex) {
  const key = await crypto.subtle.importKey(
    'raw',
    new TextEncoder().encode(password),
    { name: 'PBKDF2' },
    false,
    ['deriveBits']
  );
  const bits = await crypto.subtle.deriveBits(
    { name: 'PBKDF2', salt: hexToBytes(saltHex), iterations: 100000, hash: 'SHA-256' },
    key,
    256
  );
  return bytesToHex(new Uint8Array(bits));
}

async function signToken(user, secret) {
  const payload = {
    uid: user.uid,
    email: user.email,
    name: user.name,
    exp: Math.floor(Date.now() / 1000) + TOKEN_TTL_S,
  };
  const body = b64urlEncode(new TextEncoder().encode(JSON.stringify(payload)));
  const sig = await hmacSign(body, secret);
  return `${body}.${sig}`;
}

async function verifyAuth(request, secret) {
  const hdr = request.headers.get('Authorization') || '';
  const token = hdr.startsWith('Bearer ') ? hdr.slice(7).trim() : '';
  if (!token) return { error: json({ error: 'unauthorized', code: 'unauthorized' }, 401) };
  const parts = token.split('.');
  if (parts.length !== 2) return { error: json({ error: 'invalid token', code: 'unauthorized' }, 401) };
  const [body, sig] = parts;
  const expected = await hmacSign(body, secret);
  if (!timingSafeEqual(sig, expected)) {
    return { error: json({ error: 'invalid token', code: 'unauthorized' }, 401) };
  }
  let payload;
  try {
    payload = JSON.parse(new TextDecoder().decode(b64urlDecode(body)));
  } catch (e) {
    return { error: json({ error: 'malformed token', code: 'unauthorized' }, 401) };
  }
  if (!payload.uid || !payload.exp || payload.exp < Math.floor(Date.now() / 1000)) {
    return { error: json({ error: 'session expired', code: 'unauthorized' }, 401) };
  }
  return { user: { uid: payload.uid, email: payload.email, name: payload.name } };
}

async function hmacSign(data, secret) {
  const key = await crypto.subtle.importKey(
    'raw',
    new TextEncoder().encode(secret),
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    ['sign']
  );
  const sig = await crypto.subtle.sign('HMAC', key, new TextEncoder().encode(data));
  return b64urlEncode(new Uint8Array(sig));
}

function randomHex(nBytes) {
  const b = new Uint8Array(nBytes);
  crypto.getRandomValues(b);
  return bytesToHex(b);
}

function bytesToHex(bytes) {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

function hexToBytes(hex) {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return out;
}

function b64urlEncode(bytes) {
  let s = '';
  for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
  return btoa(s).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function b64urlDecode(str) {
  const pad = str.length % 4 === 0 ? '' : '='.repeat(4 - (str.length % 4));
  const bin = atob(str.replace(/-/g, '+').replace(/_/g, '/') + pad);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function timingSafeEqual(a, b) {
  if (typeof a !== 'string' || typeof b !== 'string' || a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return diff === 0;
}

// ---------- 一般辅助 ----------
function normEmail(s) {
  return String(s || '').trim().toLowerCase();
}

function displayNameFromEmail(email) {
  const raw = email.split('@')[0].replace(/[._-].*$/, '') || 'Driver';
  return raw.charAt(0).toUpperCase() + raw.slice(1);
}

function ownsKey(key, uid) {
  if (typeof key !== 'string') return false;
  const m = VIDEO_KEY_RE.exec(key);
  return Boolean(m && m[1] === uid);
}

function parseStem(stem) {
  const m = STEM_RE.exec(stem);
  if (!m) return { n: 1, recorded_at: null };
  const stamp = m[3];
  const n = Number(m[4]);
  const iso = `${stamp.slice(0, 4)}-${stamp.slice(4, 6)}-${stamp.slice(6, 8)}T${stamp.slice(9, 11)}:${stamp.slice(11, 13)}:${stamp.slice(13, 15)}Z`;
  return { n, recorded_at: iso };
}

async function listAllKeys(bucket, prefix) {
  const keys = [];
  let cursor;
  do {
    const res = await bucket.list({ prefix, cursor });
    for (const o of res.objects) keys.push(o.key);
    cursor = res.truncated ? res.cursor : undefined;
  } while (cursor);
  return keys;
}

function checkRateLimit(request) {
  const ip = request.headers.get('CF-Connecting-IP') || 'unknown';
  const now = Date.now();
  const rec = failures.get(ip);
  if (rec && rec.reset <= now) failures.delete(ip);
  else if (rec && rec.n >= FAIL_LIMIT) {
    return json({ error: 'Too many attempts. Try again later.', code: 'rate_limited' }, 429);
  }
  return null;
}

function recordFailure(request) {
  const ip = request.headers.get('CF-Connecting-IP') || 'unknown';
  const now = Date.now();
  const rec = failures.get(ip) || { n: 0, reset: now + FAIL_WINDOW_MS };
  rec.n += 1;
  failures.set(ip, rec);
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
    'Access-Control-Allow-Methods': 'GET, POST, PUT, DELETE, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization',
    'Access-Control-Max-Age': '86400',
    Vary: 'Origin',
  };
  if (origin && (allowed.includes('*') || allowed.includes(origin))) {
    h['Access-Control-Allow-Origin'] = origin;
  }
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

'use strict';
/*
 * 纯 HTML + JS，没有 build step。录影 chunk 即时写进 IndexedDB，上传走 Worker 的 multipart API。
 */
(() => {
  const APP_VERSION = '0.1.0';
  const BUILD = '2026-11-05a'; // 改版时更新，诊断模式会显示，用来确认手机载入的是新版
  const DEBUG = /[?&]debug=1\b/.test(location.search); // 网址加 ?debug=1 显示镜头诊断资讯
  const CFG = Object.assign(
    {
      API_BASE: '',
      MAX_SECONDS: 30 * 60, // 录满自动停止
      MIN_SECONDS: 3 * 60, // 少於这个长度提示太短
      BASELINE_SECONDS: 5, // 录影开始前的缓冲
      TIMESLICE_MS: 10000, // 每 10 秒一个 chunk
      PART_SIZE: 8 * 1024 * 1024, // multipart 每块 8 MiB（R2 要求除最後一块外 ≥ 5 MiB 且大小相同）
      VIDEO_BPS: 6000000, // 录影码率 6 Mbps
      REVEAL_MS: 8000, // 黑屏模式下轻触显示预览的时间
      STALL_MS: 60000, // 上传一块时超过这麽久完全没进度，视为断线并重试
      RESPONSE_WAIT_MS: 5 * 60000, // 一块已全部送出後，等伺服器回应的上限（慢速网路要先排空缓冲区）
    },
    window.RECORDER_CONFIG || {}
  );
  CFG.API_BASE = String(CFG.API_BASE || '').replace(/\/+$/, '');

  // 测试版固定第 1 趟、实际行程；同一人的多段录影靠档名时间戳区分
  const TRIP = 1;
  const TRIP_TYPE = 'real_drive';

  const MIME_CANDIDATES = ['video/mp4;codecs=avc1', 'video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'];

  // ---------------------------------------------------------------- 介面文字
  // HTML 里用 data-text="key" 指向这里；{x} 是执行时代入的值
  const TEXT = {
      loginTitle: 'Enter invite code',
      loginHint: 'The researcher gives each participant one invite code.',
      next: 'Next',
      back: 'Back',
      loginBad: 'Invalid invite code',
      loginRate: 'Too many attempts. Try again in 15 minutes.',
      netErr: 'Cannot reach the server. Check your connection and try again.',
      consentTitle: 'Consent',
      consentLabel: 'I have signed the Information Sheet and Consent Form',
      consentNote: 'This page is intended solely for the purpose of obtaining video data; audio data is not included. Furthermore, no other data such as location will be collected.',
      participantIs: 'Participant Code: {p}',
      pending: '{n} recording(s) on this phone are not uploaded yet',
      gotoUpload: 'Go to upload',
      tip1: 'Please position your head in the center, ensuring both your head and shoulders are within the frame',
      tip2: 'Kindly leave some space above the top of your head',
      tip3: 'Please mount your phone inside the vehicle, ensuring it does not obstruct the driver\'s view',
      tip4: 'Please do not touch your phone while driving; drive carefully',
      camInfo: '{w}×{h} · {fps} fps · {cam}',
      camFront: 'Front Camera',
      camBack: 'Rear Camera',
      warnLowRes: 'Resolution is below 720p, the face may be too small. Try switching camera or browser.',
      warnHighFps: 'Frame rate is above 30 fps.',
      warnLandscape: 'Landscape video is detected. Please mount the phone to portrait.',
      warnStorage: 'About {gb} GB free on this phone, a {max} minute recording needs about {need} GB.',
      switchCam: 'Switch Camera',
      start: 'Start Recording',
      camDenied: 'Cannot open the camera ({e}). Allow camera access for this page in browser settings, then reload.',
      noRecorder: 'This browser cannot record video. Please use the latest Chrome (Android) or Safari (iPhone).',
      insecure: 'This page must be opened over https to use the camera.',
      cdText: 'Look straight ahead and stay still.',
      goText: 'You can drive now. Do not touch the phone.',
      tapToShow: 'Tap to show preview',
      stop: 'Stop',
      stopConfirm: 'Stop recording? Do not do this while driving.',
      wakeWarn: 'This browser cannot keep the screen awake. Please turn off auto lock / screen timeout in phone settings first.',
      interruptedTitle: 'Recording interrupted',
      interruptedText: '{m} minutes saved. Recording stops when the page goes to the background, nothing recorded is lost.',
      newSegment: 'Record another segment',
      doneTitle: 'Recording finished',
      doneInfo: 'Length {d}, size {s}',
      tooShort: 'Shorter than {min} minutes, it may be too short to analyse. Upload anyway?',
      uploadNow: 'Upload now',
      uploadLater: 'Upload later (keep on phone)',
      deleteRec: 'Delete this recording',
      deleteConfirm: 'Delete this recording? This cannot be undone.',
      uploadTitle: 'Upload recordings',
      wifiHint: 'Stay on this page and do not lock the screen while uploading.',
      cellular: 'You seem to be on mobile data. Uploading will use a lot of data.',
      noPending: 'No recordings waiting to be uploaded.',
      upload: 'Upload',
      resume: 'Resume upload',
      uploading: 'Uploading {p}%',
      preparing: 'Preparing…',
      finishing: 'Finishing…',
      retrying: 'Connection lost, retrying…',
      waitingOnline: 'Waiting for connection…',
      uploadFail: 'Upload failed ({e}). Tap "Resume upload" later.',
      uploaded: 'Uploaded. You can close this page.',
      recordNext: 'Back to start',
      landscape: 'Please hold the phone upright',
      recLabel: 'Recording of {date}',
      autoStopped: 'Reached {max} minutes, stopped automatically.',
      storageFull: 'Phone storage is full. Recording stopped and what was recorded is saved.',
      recovered: 'The last recording did not end normally. The saved part is here.',
      leaveWarn: 'Recording or upload in progress',
  };

  // ---------------------------------------------------------------- state
  const S = {
    invite: null,
    participant: null,
    facing: 'user',
    stream: null,
    cur: null, // 进行中的录影
    wake: null,
    interruptPromise: null,
    doneId: null,
    uploading: false,
    revealTimer: null,
    tickTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function t(key, vars) {
    let s = TEXT[key] || key;
    if (vars) for (const [k, v] of Object.entries(vars)) s = s.split('{' + k + '}').join(String(v));
    return s;
  }

  function fillText() {
    document.querySelectorAll('[data-text]').forEach((el) => {
      el.textContent = t(el.dataset.text);
    });
    $('inviteInput').placeholder = 'e.g. KXI723';
    $('doneShort').textContent = t('tooShort', { min: CFG.MIN_SECONDS / 60 });
  }

  const store = {
    get(k) { try { return localStorage.getItem('rec.' + k); } catch (e) { return null; } },
    set(k, v) { try { localStorage.setItem('rec.' + k, v); } catch (e) { /* ignore */ } },
    del(k) { try { localStorage.removeItem('rec.' + k); } catch (e) { /* ignore */ } },
  };

  function show(name) {
    document.querySelectorAll('.screen').forEach((s) => { s.hidden = s.id !== 's-' + name; });
    document.body.dataset.screen = name;
    window.scrollTo(0, 0);
  }

  // ---------------------------------------------------------------- utils
  const pad = (n) => String(Math.floor(Math.abs(n))).padStart(2, '0');
  const round1 = (x) => Math.round(x * 10) / 10;

  function fmtStamp(d) {
    return `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
  }
  function isoLocal(d) {
    const off = -d.getTimezoneOffset();
    const sign = off >= 0 ? '+' : '-';
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}${sign}${pad(off / 60)}:${pad(off % 60)}`;
  }
  function fmtDur(s) {
    s = Math.max(0, Math.floor(s || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    return (h ? h + ':' + pad(m) : pad(m)) + ':' + pad(s % 60);
  }
  function fmtSize(b) {
    if (b >= 1e9) return (b / 1e9).toFixed(2) + ' GB';
    if (b >= 1e6) return (b / 1e6).toFixed(0) + ' MB';
    return Math.max(1, Math.round(b / 1e3)) + ' KB';
  }
  const extOf = (mime) => (/^video\/mp4/i.test(mime || '') ? 'mp4' : 'webm');
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  // ---------------------------------------------------------------- IndexedDB
  // iPhone Safari 在网页切到背景一段时间後，会在背後关掉 IndexedDB 连线（"The database connection is closing"）。
  // 所以连线被关时要清掉快取，遇到这类错误就重新开启连线再试一次（写入都是 put/delete，重做不会出错）。
  const idb = {
    db: null,
    open() {
      if (this.db) return Promise.resolve(this.db);
      return new Promise((resolve, reject) => {
        const r = indexedDB.open('test-recorder', 1);
        r.onupgradeneeded = () => {
          const db = r.result;
          db.createObjectStore('recordings', { keyPath: 'id' });
          db.createObjectStore('chunks', { keyPath: ['recId', 'seq'] });
        };
        r.onsuccess = () => {
          const db = r.result;
          db.onclose = () => { if (this.db === db) this.db = null; };
          db.onversionchange = () => { db.close(); if (this.db === db) this.db = null; };
          this.db = db;
          resolve(db);
        };
        r.onerror = () => reject(r.error);
      });
    },
    async run(name, mode, fn, retried) {
      const db = await this.open();
      try {
        return await new Promise((resolve, reject) => {
          const tx = db.transaction(name, mode);   // 连线已关闭时这里会直接丢 InvalidStateError
          let out;
          const req = fn(tx.objectStore(name));
          if (req) req.onsuccess = () => { out = req.result; };
          tx.oncomplete = () => resolve(out);
          tx.onerror = () => reject(tx.error);
          tx.onabort = () => reject(tx.error || new Error('transaction aborted'));
        });
      } catch (e) {
        const stale = e && (e.name === 'InvalidStateError' || e.name === 'UnknownError' || /closing|closed/i.test(e.message || ''));
        if (stale && !retried) {
          try { db.close(); } catch (e2) { /* ignore */ }
          if (this.db === db) this.db = null;
          return this.run(name, mode, fn, true);
        }
        throw e;
      }
    },
    put(name, v) { return this.run(name, 'readwrite', (s) => s.put(v)); },
    get(name, k) { return this.run(name, 'readonly', (s) => s.get(k)); },
    all(name, range) { return this.run(name, 'readonly', (s) => s.getAll(range)); },
    del(name, k) { return this.run(name, 'readwrite', (s) => s.delete(k)); },
  };
  const chunkRange = (id) => IDBKeyRange.bound([id, 0], [id, Number.MAX_SAFE_INTEGER]);

  async function deleteRecording(id) {
    await idb.del('chunks', chunkRange(id));
    await idb.del('recordings', id);
  }

  // 页面关掉或当机时还在 "recording" 的记录，改成可上传
  async function recoverStale() {
    const list = await idb.all('recordings');
    for (const r of list) {
      if (r.status !== 'recording') continue;
      r.status = 'ready';
      r.recovered = true;
      const d = r.meta.duration_s || round1((r.chunks || 0) * CFG.TIMESLICE_MS / 1000);
      r.meta.duration_s = d;
      r.meta.stop_reason = 'page_closed';
      r.meta.interruptions.push({ at_s: d, reason: 'page_closed' });
      await idb.put('recordings', r);
    }
  }

  // ---------------------------------------------------------------- API
  async function api(path, body) {
    let res;
    try {
      res = await fetch(CFG.API_BASE + path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Invite-Code': S.invite || '' },
        body: JSON.stringify(body || {}),
      });
    } catch (e) {
      throw Object.assign(new Error('network'), { network: true });
    }
    let data = null;
    try { data = await res.json(); } catch (e) { /* ignore */ }
    if (!res.ok) {
      throw Object.assign(new Error((data && data.error) || 'HTTP ' + res.status), {
        status: res.status,
        code: data && data.code,
        data,
      });
    }
    return data;
  }

  // 不设总时限（慢速网路只要持续有进度就继续传），只在连续 STALL_MS 没进度时中止重试
  function putPart(url, blob, onProgress) {
    return new Promise((resolve, reject) => {
      const x = new XMLHttpRequest();
      let last = Date.now();
      let sent = false; // 整块已交给网路层，之後不会再有进度事件，只等伺服器回应
      const watchdog = setInterval(() => {
        if (document.visibilityState !== 'visible') last = Date.now(); // 在背景时不计
        else if (Date.now() - last > (sent ? CFG.RESPONSE_WAIT_MS : CFG.STALL_MS)) x.abort();
      }, 5000);
      x.open('PUT', url);
      x.setRequestHeader('X-Invite-Code', S.invite || '');
      x.upload.onprogress = (e) => {
        last = Date.now();
        if (e.lengthComputable && e.loaded >= e.total) sent = true;
        onProgress(e.loaded);
      };
      x.upload.onload = () => {
        last = Date.now();
        sent = true;
      };
      x.onload = () => {
        clearInterval(watchdog);
        let d = null;
        try { d = JSON.parse(x.responseText); } catch (e) { /* ignore */ }
        if (x.status >= 200 && x.status < 300 && d && d.etag) resolve(d);
        else reject(Object.assign(new Error((d && d.error) || 'HTTP ' + x.status), { status: x.status, code: d && d.code }));
      };
      x.onerror = x.onabort = x.ontimeout = () => {
        clearInterval(watchdog);
        reject(Object.assign(new Error('network'), { network: true }));
      };
      x.send(blob);
    });
  }

  function waitOnline() {
    if (navigator.onLine !== false) return Promise.resolve();
    return new Promise((r) => window.addEventListener('online', r, { once: true }));
  }

  // 网路错误与 5xx 会自动重试；4xx 直接丢出
  async function withRetry(fn, ui) {
    let delay = 2000;
    for (let attempt = 1; ; attempt++) {
      try {
        return await fn();
      } catch (e) {
        const retriable = e.network || e.status >= 500 || e.status === 429;
        if (!retriable || attempt >= 10) throw e;
        if (navigator.onLine === false) {
          ui && ui.status(t('waitingOnline'));
          await waitOnline();
        } else {
          ui && ui.status(t('retrying'));
          await sleep(delay);
          delay = Math.min(delay * 2, 30000);
        }
      }
    }
  }

  // ---------------------------------------------------------------- login
  async function login(code, silent) {
    S.invite = String(code || '').trim().toUpperCase();
    if (!S.invite) return false;
    try {
      const r = await api('/api/session');
      S.participant = r.participant;
      store.set('invite', S.invite);
      $('participantLabel').textContent = t('participantIs', { p: S.participant });
      return true;
    } catch (e) {
      if (!silent) $('loginErr').textContent = e.status === 401 ? t('loginBad') : e.status === 429 ? t('loginRate') : t('netErr');
      if (e.status === 401) store.del('invite');
      S.invite = null;
      return false;
    }
  }

  async function updatePending() {
    const n = (await idb.all('recordings')).filter((r) => r.status === 'ready' && r.participant === S.participant).length;
    $('pendingBox').hidden = n === 0;
    $('pendingText').textContent = t('pending', { n });
  }

  // ---------------------------------------------------------------- camera
  function stopStream() {
    if (S.stream) S.stream.getTracks().forEach((tr) => tr.stop());
    S.stream = null;
    $('preview').srcObject = null;
    $('recPreview').srcObject = null;
  }

  // 各家手机浏览器对 width/height 的解读不同：有的以萤幕方向为准，有的以感光元件（永远是横的）为准，
  // 只请求直向 1080×1920 时，後者反而会给出横向画面。所以依序尝试，选第一个方向与萤幕一致的串流。
  const CAMERA_REQUESTS = [
    { name: 'portrait_1080x1920', video: { width: { ideal: 1080 }, height: { ideal: 1920 }, frameRate: { ideal: 30, max: 30 } } },
    { name: 'landscape_1920x1080', video: { width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30, max: 30 } } },
    { name: 'browser_default', video: {} },
  ];

  async function requestStream(facing, req) {
    try {
      return await navigator.mediaDevices.getUserMedia({ audio: false, video: Object.assign({ facingMode: facing }, req.video) });
    } catch (e) {
      if (e && e.name === 'OverconstrainedError') return null;
      throw e; // 例如使用者拒绝相机权限
    }
  }

  // 把串流接到预览 <video>，等第一帧尺寸出来（最多 3 秒）
  async function frameSize(v, stream) {
    v.srcObject = stream;
    v.play().catch(() => {});
    for (let i = 0; i < 30 && !v.videoWidth; i++) await sleep(100);
    return { w: v.videoWidth, h: v.videoHeight };
  }

  async function openCamera(facing) {
    stopStream();
    const v = $('preview');
    const wantPortrait = window.innerHeight >= window.innerWidth;
    let fallback = null;
    let stream = null;
    let chosen = null;
    S.camDiag = [];
    for (const req of CAMERA_REQUESTS) {
      const s = await requestStream(facing, req);
      if (!s) continue;
      const { w, h } = await frameSize(v, s);
      const ts = (s.getVideoTracks()[0].getSettings && s.getVideoTracks()[0].getSettings()) || {};
      S.camDiag.push(`${req.name}: video ${w}x${h}, track ${ts.width}x${ts.height}`);
      if (!wantPortrait || !w || h >= w) { stream = s; chosen = req; break; }
      if (!fallback) fallback = req;
      s.getTracks().forEach((tr) => tr.stop()); // iPhone 同一时间只能开一个镜头，先关再试下一组
    }
    if (!stream) {
      // 每一组都是横的：用第一组可用的设定，交给横向警告提醒参与者
      chosen = fallback || CAMERA_REQUESTS[CAMERA_REQUESTS.length - 1];
      stream = await requestStream(facing, chosen);
      if (!stream) throw new Error('No camera mode available');
      await frameSize(v, stream);
    }
    S.stream = stream;
    S.facing = facing;
    S.cameraRequest = chosen.name;
    v.classList.toggle('mirror', isFront());
    v.onloadedmetadata = v.onresize = updateCamInfo; // resize：手机转向时画面尺寸会变
    updateCamInfo();
  }

  // 宽高以 <video> 实际收到的画面为准（就是会录进档案的方向）。
  // 手机上 getSettings() 常回报感光元件原生的横向尺寸，即使画面其实是直的，所以只另存备查。
  function camSettings() {
    const tr = S.stream && S.stream.getVideoTracks()[0];
    const s = (tr && tr.getSettings && tr.getSettings()) || {};
    const v = $('preview');
    return {
      width: v.videoWidth || s.width || null,
      height: v.videoHeight || s.height || null,
      frameRate: s.frameRate ? Math.round(s.frameRate * 100) / 100 : null,
      facingMode: s.facingMode || null,
      requested_facing_mode: S.facing,
      track_width: s.width || null,
      track_height: s.height || null,
      camera_request: S.cameraRequest || null, // 实际采用的是哪一组 constraints，方便日後排查
    };
  }

  function isFront() {
    const s = camSettings();
    return (s.facingMode || S.facing) === 'user';
  }

  function updateCamInfo() {
    if (!S.stream) return;
    const s = camSettings();
    const cam = s.facingMode === 'user' ? t('camFront') : s.facingMode === 'environment' ? t('camBack')
      : S.facing === 'user' ? t('camFront') + '?' : t('camBack') + '?';
    $('camInfo').textContent = t('camInfo', { w: s.width || '?', h: s.height || '?', fps: s.frameRate || '?', cam });
    const warns = [];
    if (s.width && s.height && Math.min(s.width, s.height) < 720) warns.push(t('warnLowRes'));
    if (s.frameRate && s.frameRate > 30.5) warns.push(t('warnHighFps'));
    if (s.width && s.height && s.width > s.height) warns.push(t('warnLandscape'));
    if (S.storageWarn) warns.push(S.storageWarn);
    $('camWarn').textContent = warns.join(' ');
    $('camWarn').hidden = warns.length === 0;
    $('preview').classList.toggle('mirror', isFront());
    if (DEBUG) showDebug(s);
    // 预览框跟画面同比例，虚线人形才会对准实际录到的范围
    if (s.width && s.height) {
      $('stage').style.aspectRatio = s.width + ' / ' + s.height;
      // 高度上限 78vh，宽度上限按实际比例换算（横向画面如笔电 webcam 才不会被压成小横条）
      $('stage').style.maxWidth = 'calc(78vh * ' + s.width + ' / ' + s.height + ')';
    }
  }

  function showDebug(s) {
    const o = screen.orientation ? screen.orientation.type : 'n/a';
    $('debugBox').hidden = false;
    $('debugBox').textContent = [
      'build ' + BUILD,
      `window ${innerWidth}x${innerHeight}, screen.orientation ${o}`,
      'tried:',
      ...(S.camDiag || []).map((x) => '  ' + x),
      `chosen: ${S.cameraRequest}, now video ${s.width}x${s.height}, track ${s.track_width}x${s.track_height}`,
      navigator.userAgent,
    ].join('\n');
  }

  async function checkStorage() {
    S.storageWarn = '';
    try {
      if (navigator.storage && navigator.storage.persist) await navigator.storage.persist();
      if (navigator.storage && navigator.storage.estimate) {
        const est = await navigator.storage.estimate();
        const free = (est.quota || 0) - (est.usage || 0);
        const need = (CFG.VIDEO_BPS * CFG.MAX_SECONDS) / 8;
        if (est.quota && free < need) {
          S.storageWarn = t('warnStorage', { gb: (free / 1e9).toFixed(1), max: CFG.MAX_SECONDS / 60, need: (need / 1e9).toFixed(1) });
        }
      }
    } catch (e) { /* ignore */ }
  }

  async function enterSetup() {
    show('setup');
    $('camInfo').textContent = '';
    $('camWarn').hidden = true;
    $('wakeWarnSetup').hidden = 'wakeLock' in navigator;
    if (!window.isSecureContext) return fail(t('insecure'));
    if (!window.MediaRecorder || !navigator.mediaDevices) return fail(t('noRecorder'));
    $('startBtn').disabled = true;
    try {
      await checkStorage();
      await openCamera(S.facing);
      $('startBtn').disabled = false;
    } catch (e) {
      fail(t('camDenied', { e: (e && (e.name || e.message)) || e }));
    }
    function fail(msg) {
      $('camWarn').textContent = msg;
      $('camWarn').hidden = false;
      $('startBtn').disabled = true;
    }
  }

  function pickMime() {
    if (!window.MediaRecorder || !MediaRecorder.isTypeSupported) return '';
    return MIME_CANDIDATES.find((m) => MediaRecorder.isTypeSupported(m)) || '';
  }

  // ---------------------------------------------------------------- wake lock
  // 录影与上传期间都保持萤幕常亮；页面切走时系统会自动释放，回来再重新取得
  async function wakeOn() {
    if (!('wakeLock' in navigator)) return false;
    try {
      if (!S.wake || S.wake.released) S.wake = await navigator.wakeLock.request('screen');
      return true;
    } catch (e) {
      return false;
    }
  }
  function wakeOff() {
    if (S.wake) S.wake.release().catch(() => {});
    S.wake = null;
  }

  // ---------------------------------------------------------------- recording
  function elapsed() {
    return S.cur ? (performance.now() - S.cur.t0) / 1000 : 0;
  }

  async function startRecording() {
    const mime = pickMime();
    const opts = { videoBitsPerSecond: CFG.VIDEO_BPS };
    if (mime) opts.mimeType = mime;
    let recorder;
    try {
      recorder = new MediaRecorder(S.stream, opts);
    } catch (e) {
      recorder = new MediaRecorder(S.stream); // 极少数浏览器不吃参数
    }

    const now = new Date();
    const stamp = fmtStamp(now);
    const id = stamp + '_' + Math.random().toString(36).slice(2, 7);
    const record = {
      id,
      participant: S.participant,
      stamp,
      created: Date.now(),
      status: 'recording',
      bytes: 0,
      chunks: 0,
      meta: {
        app: 'test-recorder',
        app_version: APP_VERSION,
        participant_code: S.participant,
        trip: TRIP,
        trip_type: TRIP_TYPE,
        consent_confirmed: true,
        started_at: isoLocal(now),
        duration_s: 0,
        baseline_start_s: 0,
        baseline_end_s: CFG.BASELINE_SECONDS,
        mime_type: mime,
        video_bits_per_second: CFG.VIDEO_BPS,
        track_settings: camSettings(),
        preview_mirrored: isFront(),
        interruptions: [],
        stop_reason: null,
        user_agent: navigator.userAgent,
      },
    };
    await idb.put('recordings', record);

    const cur = { record, recorder, seq: 0, chain: Promise.resolve(), t0: 0, stopPromise: null, phase: 'baseline' };
    S.cur = cur;

    recorder.ondataavailable = (e) => {
      if (!e.data || !e.data.size) return;
      const seq = cur.seq++;
      cur.record.bytes += e.data.size;
      cur.record.chunks = cur.seq;
      if (cur.t0) cur.record.meta.duration_s = round1((performance.now() - cur.t0) / 1000);
      const blob = e.data;
      cur.chain = cur.chain
        .then(() => idb.put('chunks', { recId: id, seq, blob }))
        .then(() => idb.put('recordings', cur.record))
        .catch((err) => onWriteError(cur, err));
    };
    recorder.onerror = (e) => {
      cur.record.meta.interruptions.push({ at_s: round1(elapsed()), reason: 'recorder_error: ' + ((e.error && e.error.name) || 'unknown') });
      stopRecording('recorder_error').then((r) => r && showDone(r));
    };
    const track = S.stream.getVideoTracks()[0];
    if (track) {
      track.onended = () => {
        if (S.cur !== cur || cur.stopPromise) return;
        cur.record.meta.interruptions.push({ at_s: round1(elapsed()), reason: 'track_ended' });
        S.interruptPromise = stopRecording('interrupted');
        if (document.visibilityState === 'visible') S.interruptPromise.then(showInterrupted);
      };
    }

    const rp = $('recPreview');
    rp.srcObject = S.stream;
    rp.classList.toggle('mirror', isFront());
    rp.play().catch(() => {});
    show('record');
    $('hud').hidden = false;

    recorder.start(CFG.TIMESLICE_MS);
    cur.t0 = performance.now();
    if (recorder.mimeType) record.meta.mime_type = recorder.mimeType;
    wakeOn().then((ok) => { $('wakeWarnRec').hidden = ok; });
    tick();
    S.tickTimer = setInterval(tick, 500);
    runBaseline(cur);
  }

  function runBaseline(cur) {
    const cd = $('countdown');
    cd.hidden = false;
    $('stopBtn').hidden = true;
    $('cdText').textContent = t('cdText');
    const endAt = cur.t0 + CFG.BASELINE_SECONDS * 1000;
    const step = () => {
      if (S.cur !== cur || cur.stopPromise) { cd.hidden = true; return; }
      const left = Math.ceil((endAt - performance.now()) / 1000);
      if (left > 0) {
        $('cdNum').textContent = left;
        setTimeout(step, 200);
        return;
      }
      cur.record.meta.baseline_end_s = round1((performance.now() - cur.t0) / 1000);
      cur.phase = 'driving';
      $('cdNum').textContent = '✓';
      $('cdText').textContent = t('goText');
      $('stopBtn').hidden = false;
      setTimeout(() => {
        if (S.cur !== cur || cur.stopPromise) return;
        cd.hidden = true;
        setBlack(true);
      }, 3000);
    };
    step();
  }

  function setBlack(on) {
    clearTimeout(S.revealTimer);
    $('blackout').hidden = !on;
  }

  function reveal() {
    setBlack(false);
    S.revealTimer = setTimeout(() => {
      if (S.cur && !S.cur.stopPromise && S.cur.phase === 'driving') setBlack(true);
    }, CFG.REVEAL_MS);
  }

  function tick() {
    const cur = S.cur;
    if (!cur) return;
    const e = elapsed();
    $('recTime').textContent = $('blackTime').textContent = fmtDur(e);
    if (e >= CFG.MAX_SECONDS && !cur.stopPromise) {
      stopRecording('auto_max_duration').then((r) => r && showDone(r, t('autoStopped', { max: CFG.MAX_SECONDS / 60 })));
    }
  }

  function onWriteError(cur, err) {
    if (cur.writeFailed) return;
    cur.writeFailed = true;
    cur.record.meta.interruptions.push({ at_s: round1(elapsed()), reason: 'storage_error: ' + ((err && err.name) || err) });
    if (S.cur === cur && !cur.stopPromise) {
      stopRecording('storage_full').then((r) => r && showDone(r, t('storageFull')));
    }
  }

  function stopRecording(reason) {
    const cur = S.cur;
    if (!cur) return Promise.resolve(null);
    if (cur.stopPromise) return cur.stopPromise;
    cur.record.meta.duration_s = round1(elapsed());
    cur.record.meta.stop_reason = reason;
    clearInterval(S.tickTimer);
    clearTimeout(S.revealTimer);
    cur.stopPromise = new Promise((resolve) => {
      let finished = false;
      const finish = async () => {
        if (finished) return;
        finished = true;
        try { await cur.chain; } catch (e) { /* 已在 onWriteError 处理 */ }
        const r = cur.record;
        if (cur.recorder.mimeType) r.meta.mime_type = cur.recorder.mimeType;
        if (!r.meta.mime_type) r.meta.mime_type = 'video/webm';
        r.status = r.chunks > 0 ? 'ready' : 'empty';
        if (r.status === 'ready') await idb.put('recordings', r).catch(() => {});
        else await deleteRecording(r.id).catch(() => {});
        if (S.cur === cur) S.cur = null;
        wakeOff();
        stopStream();
        resolve(r.status === 'ready' ? r : null);
      };
      cur.recorder.onstop = finish;
      try {
        if (cur.recorder.state !== 'inactive') cur.recorder.stop();
        else finish();
      } catch (e) {
        finish();
      }
    });
    return cur.stopPromise;
  }

  function onHidden(reason) {
    const cur = S.cur;
    if (!cur || cur.stopPromise) return;
    cur.record.meta.interruptions.push({ at_s: round1(elapsed()), reason });
    S.interruptPromise = stopRecording('interrupted');
  }

  // ---------------------------------------------------------------- after recording
  function showInterrupted(rec) {
    S.interruptPromise = null;
    if (!rec) { goHome(); return; }
    S.doneId = rec.id;
    $('interruptedText').textContent = t('interruptedText', { m: (rec.meta.duration_s / 60).toFixed(1) });
    show('interrupted');
  }

  function showDone(rec, note) {
    if (!rec) { goHome(); return; }
    S.doneId = rec.id;
    $('doneNote').hidden = !note;
    $('doneNote').textContent = note || '';
    $('doneInfo').textContent = t('doneInfo', { d: fmtDur(rec.meta.duration_s), s: fmtSize(rec.bytes) });
    $('doneShort').hidden = rec.meta.duration_s >= CFG.MIN_SECONDS;
    show('done');
  }

  // 首页 = 同意确认页，未上传的录影提示也放在这里
  function goHome() {
    show('consent');
    updatePending();
  }

  // ---------------------------------------------------------------- upload
  async function renderUploads() {
    const list = (await idb.all('recordings'))
      .filter((r) => r.status === 'ready' && r.participant === S.participant)
      .sort((a, b) => a.created - b.created);
    const box = $('uploadList');
    box.textContent = '';
    const c = navigator.connection;
    $('cellWarn').hidden = !(c && c.type === 'cellular');
    if (!list.length) {
      if ($('uploadOk').hidden) box.appendChild(el('p', 'muted', t('noPending')));
      return;
    }
    for (const r of list) box.appendChild(uploadItem(r));
  }

  function uploadItem(r) {
    const item = el('div', 'item');
    item.appendChild(el('div', 'title', t('recLabel', { date: r.meta.started_at.slice(0, 16).replace('T', ' ') })));
    item.appendChild(el('div', 'meta', `${fmtDur(r.meta.duration_s)} · ${fmtSize(r.bytes)}`));
    if (r.recovered) item.appendChild(el('div', 'meta', t('recovered')));
    const bar = el('div', 'progress');
    const fill = el('div');
    bar.appendChild(fill);
    const startedParts = r.upload && Object.keys(r.upload.parts || {}).length;
    bar.hidden = !startedParts;
    if (startedParts && r.upload.size) {
      const doneBytes = Math.min(r.upload.size, startedParts * r.upload.partSize);
      fill.style.width = ((100 * doneBytes) / r.upload.size).toFixed(1) + '%';
    }
    item.appendChild(bar);
    const status = el('div', 'meta');
    item.appendChild(status);
    const btns = el('div', 'btns');
    const up = el('button', 'primary', startedParts ? t('resume') : t('upload'));
    up.type = 'button';
    const del = el('button', 'secondary', t('deleteRec'));
    del.type = 'button';
    btns.append(up, del);
    item.appendChild(btns);

    const ui = {
      status: (s) => { status.textContent = s; },
      progress: (f) => {
        bar.hidden = false;
        fill.style.width = (f * 100).toFixed(1) + '%';
        status.textContent = t('uploading', { p: Math.floor(f * 100) });
      },
    };
    up.onclick = async () => {
      if (S.uploading) return;
      S.uploading = true;
      up.disabled = del.disabled = true;
      const waking = wakeOn(); // 一趟约 1 GB 要传几分钟，萤幕自动锁定会让上传停住
      try {
        await uploadRecording(r.id, ui);
        $('uploadOk').hidden = false;
        S.uploading = false;
        renderUploads();
      } catch (e) {
        S.uploading = false;
        up.disabled = del.disabled = false;
        up.textContent = t('resume');
        status.textContent = t('uploadFail', { e: e.network ? t('netErr') : e.message });
      } finally {
        waking.then(wakeOff);
      }
    };
    del.onclick = async () => {
      if (S.uploading || !confirm(t('deleteConfirm'))) return;
      const fresh = await idb.get('recordings', r.id);
      if (fresh && fresh.upload) api('/api/upload/abort', { key: fresh.upload.key, uploadId: fresh.upload.uploadId }).catch(() => {});
      await deleteRecording(r.id);
      renderUploads();
    };
    return item;
  }

  async function uploadRecording(id, ui, isRetry) {
    ui.status(t('preparing'));
    const rec = await idb.get('recordings', id);
    if (!rec) throw new Error('recording not found');
    const chunks = (await idb.all('chunks', chunkRange(id))).sort((a, b) => a.seq - b.seq);
    if (!chunks.length) throw new Error('no data');
    const type = (rec.meta.mime_type || 'video/webm').split(';')[0];
    const blob = new Blob(chunks.map((c) => c.blob), { type });
    const size = blob.size;
    const P = CFG.PART_SIZE;

    if (!rec.upload || rec.upload.size !== size || rec.upload.partSize !== P) {
      let r;
      try {
        r = await withRetry(() => api('/api/upload/create', { trip: rec.meta.trip, stamp: rec.stamp, ext: extOf(rec.meta.mime_type) }), ui);
      } catch (e) {
        if (e.code === 'exists') {
          // 之前其实已经传完，只是没收到成功回应：补写 metadata 就好
          await finishUpload(rec, e.data.key, null, [], size, ui);
          return;
        }
        throw e;
      }
      rec.upload = { key: r.key, uploadId: r.uploadId, size, partSize: P, parts: {} };
      await idb.put('recordings', rec);
    }

    const { key, uploadId } = rec.upload;
    const n = Math.max(1, Math.ceil(size / P));
    let done = 0;
    for (let i = 1; i <= n; i++) if (rec.upload.parts[i]) done += Math.min(P, size - (i - 1) * P);
    ui.progress(done / size);

    try {
      for (let i = 1; i <= n; i++) {
        if (rec.upload.parts[i]) continue;
        const part = blob.slice((i - 1) * P, Math.min(i * P, size));
        const url = `${CFG.API_BASE}/api/upload/part?key=${encodeURIComponent(key)}&uploadId=${encodeURIComponent(uploadId)}&partNumber=${i}`;
        const r = await withRetry(() => putPart(url, part, (loaded) => ui.progress((done + loaded) / size)), ui);
        rec.upload.parts[i] = r.etag;
        await idb.put('recordings', rec);
        done += part.size;
        ui.progress(done / size);
      }
      const parts = Object.entries(rec.upload.parts).map(([k, v]) => ({ partNumber: Number(k), etag: v }));
      await finishUpload(rec, key, uploadId, parts, size, ui);
    } catch (e) {
      // multipart upload 过期（R2 预设 7 天）或被清掉：从头再传一次
      if (e.code === 'no_such_upload' && !isRetry) {
        rec.upload = null;
        await idb.put('recordings', rec);
        return uploadRecording(id, ui, true);
      }
      throw e;
    }
  }

  async function finishUpload(rec, key, uploadId, parts, size, ui) {
    ui.status(t('finishing'));
    const metadata = Object.assign({}, rec.meta, { participant_code: rec.participant, file_size_bytes: size });
    await withRetry(() => api('/api/upload/complete', { key, uploadId, parts, metadata }), ui);
    await deleteRecording(rec.id); // 成功後清掉手机里的暂存
  }

  // ---------------------------------------------------------------- events
  function bind() {
    const doLogin = async () => {
      $('loginErr').textContent = '';
      $('loginBtn').disabled = true;
      const ok = await login($('inviteInput').value, false);
      $('loginBtn').disabled = false;
      if (ok) goHome();
    };
    $('loginBtn').onclick = doLogin;
    $('inviteInput').onkeydown = (e) => { if (e.key === 'Enter') doLogin(); };

    $('consentChk').onchange = () => { $('consentBtn').disabled = !$('consentChk').checked; };
    $('consentBtn').onclick = enterSetup;
    $('gotoUploadBtn').onclick = gotoUpload;

    $('switchCamBtn').onclick = async () => {
      $('switchCamBtn').disabled = true;
      try {
        await openCamera(S.facing === 'user' ? 'environment' : 'user');
      } catch (e) {
        try { await openCamera(S.facing); } catch (e2) { /* ignore */ }
      }
      $('switchCamBtn').disabled = false;
    };
    $('startBtn').onclick = () => {
      $('startBtn').disabled = true;
      startRecording().catch((e) => {
        alert(e && e.message ? e.message : String(e));
        enterSetup();
      });
    };
    $('setupBackBtn').onclick = () => { stopStream(); goHome(); };

    $('blackout').onclick = reveal;
    $('stopBtn').onclick = () => {
      if (!S.cur || S.cur.stopPromise) return;
      if (!confirm(t('stopConfirm'))) { reveal(); return; }
      stopRecording('user').then(showDone);
    };

    $('intUploadBtn').onclick = gotoUpload;
    $('intNewBtn').onclick = enterSetup;

    $('doneUploadBtn').onclick = gotoUpload;
    $('doneLaterBtn').onclick = goHome;
    $('doneDeleteBtn').onclick = async () => {
      if (!confirm(t('deleteConfirm'))) return;
      await deleteRecording(S.doneId);
      goHome();
    };

    $('uploadBackBtn').onclick = () => {
      if (S.uploading) return;
      $('uploadOk').hidden = true;
      goHome();
    };

    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'hidden') {
        onHidden('visibilitychange');
      } else {
        if (S.interruptPromise) S.interruptPromise.then(showInterrupted);
        else if ((S.cur && !S.cur.stopPromise) || S.uploading) wakeOn(); // wake lock 在切走时会被系统释放
      }
    });
    window.addEventListener('pagehide', () => onHidden('pagehide'));
    window.addEventListener('beforeunload', (e) => {
      if ((S.cur && !S.cur.stopPromise) || S.uploading) {
        e.preventDefault();
        e.returnValue = t('leaveWarn');
      }
    });
  }

  function gotoUpload() {
    $('uploadOk').hidden = true;
    show('upload');
    renderUploads();
  }

  async function init() {
    bind();
    fillText();
    try {
      await recoverStale();
    } catch (e) {
      /* IndexedDB 不可用时仍可登入，只是录影会失败 */
    }
    const saved = store.get('invite');
    if (saved && (await login(saved, true))) goHome();
    else {
      if (saved) $('inviteInput').value = saved;
      show('login');
    }
  }

  init();
})();

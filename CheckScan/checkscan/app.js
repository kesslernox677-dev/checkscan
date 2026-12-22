'use strict';
const $ = s => document.querySelector(s);
const app = $('#app');
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const settings = {
  get digits() { return +localStorage.getItem('digits') || 9; },
  get auto() { return localStorage.getItem('auto') !== 'off'; },
  get pin() { return localStorage.getItem('pin') || ''; }
};

function toast(msg) {
  const t = $('#toast'); t.textContent = msg; t.className = 'on';
  clearTimeout(t.timer); t.timer = setTimeout(() => t.className = '', 3500);
}

/* ---------- storage (IndexedDB, on this phone only) ---------- */
let dbp;
const db = () => dbp ||= new Promise((ok, no) => {
  const r = indexedDB.open('checkscan', 1);
  r.onupgradeneeded = () => r.result.createObjectStore('checks', { keyPath: 'id', autoIncrement: true });
  r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error);
});
async function tx(mode, fn) {
  const d = await db();
  return new Promise((ok, no) => {
    const t = d.transaction('checks', mode), req = fn(t.objectStore('checks'));
    t.oncomplete = () => ok(req.result); t.onerror = t.onabort = () => no(t.error);
  });
}
const allChecks = async () => (await tx('readonly', s => s.getAll())).reverse();
const fileName = c => c.number + (c.copy > 1 ? '_' + c.copy : '') + '.jpg';
const asFile = c => new File([c.blob], fileName(c), { type: 'image/jpeg' });

/* ---------- libraries ---------- */
let cvReady;
function loadCV() {
  return cvReady ||= new Promise((ok, no) => {
    const s = document.createElement('script');
    s.src = 'vendor/opencv.js';
    s.onerror = () => { cvReady = null; no(new Error('Cannot load the crop tool')); };
    s.onload = () => {
      // cv may be a promise-like module; poll until Mat exists
      const wait = () => {
        if (window.cv && window.cv.Mat) return ok(true);
        if (window.cv instanceof Promise) return window.cv.then(m => { window.cv = m; ok(true); });
        setTimeout(wait, 50);
      };
      wait();
    };
    document.head.appendChild(s);
  });
}
let ocrP;
function ocrWorker() {
  const base = new URL('vendor/', location.href).href;
  return ocrP ||= Tesseract.createWorker('eng', 1, {
    workerPath: base + 'worker.min.js', corePath: base + 'core', langPath: base + 'lang'
  }).catch(e => { ocrP = null; throw e; });
}

/* ---------- image helpers ---------- */
function canvasOf(w, h) { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; }
function fit(src, sw, sh, max) {
  const k = Math.min(1, max / Math.max(sw, sh));
  const c = canvasOf(Math.round(sw * k), Math.round(sh * k));
  c.getContext('2d').drawImage(src, 0, 0, c.width, c.height);
  return c;
}
const fullFrame = c => [[0, 0], [c.width, 0], [c.width, c.height], [0, c.height]];
const order = p => {
  const s = [...p].sort((a, b) => (a[0] + a[1]) - (b[0] + b[1]));
  const d = [...p].sort((a, b) => (a[1] - a[0]) - (b[1] - b[0]));
  return [s[0], d[0], s[3], d[3]]; // top-left, top-right, bottom-right, bottom-left
};

/* find the 4 corners of the check, or null */
function findCorners(canvas) {
  const small = fit(canvas, canvas.width, canvas.height, 600), k = canvas.width / small.width;
  const total = small.width * small.height;
  const src = cv.imread(small), gray = new cv.Mat(), mask = new cv.Mat(), kernel = cv.Mat.ones(3, 3, cv.CV_8U);
  let best = null, bestArea = total * 0.12;
  const len = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const scan = () => {
    const list = new cv.MatVector(), hier = new cv.Mat();
    cv.findContours(mask, list, hier, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);
    for (let i = 0; i < list.size(); i++) {
      const c = list.get(i), hull = new cv.Mat(), a = new cv.Mat();
      cv.convexHull(c, hull);
      const round = cv.arcLength(hull, true), solid = Math.abs(cv.contourArea(hull));
      for (const e of [0.02, 0.035, 0.05]) {
        if (solid <= bestArea || solid > total * 0.98) break;
        cv.approxPolyDP(hull, a, e * round, true);
        if (a.rows !== 4) continue;
        const q = order([0, 1, 2, 3].map(j => [a.data32S[j * 2], a.data32S[j * 2 + 1]]));
        const w = (len(q[0], q[1]) + len(q[3], q[2])) / 2, h = (len(q[0], q[3]) + len(q[1], q[2])) / 2;
        const ratio = Math.max(w, h) / Math.min(w, h), area = Math.abs(cv.contourArea(a));
        // a check is a long rectangle: this skips doors, papers and screens
        if (ratio > 1.9 && ratio < 3.6 && area > bestArea) { bestArea = area; best = q.map(([x, y]) => [x * k, y * k]); }
        break;
      }
      c.delete(); hull.delete(); a.delete();
    }
    list.delete(); hier.delete();
  };
  try {
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, gray, new cv.Size(5, 5), 0);
    cv.Canny(gray, mask, 40, 120); cv.dilate(mask, mask, kernel); scan();      // edges
    cv.threshold(gray, mask, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU); scan(); // light check, darker table
  } finally { [src, gray, mask, kernel].forEach(m => m.delete()); }
  return best;
}

/* straighten the whole check. Nothing inside it is cut. */
function warp(canvas, q) {
  const len = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const w = Math.round(Math.max(len(q[0], q[1]), len(q[3], q[2])));
  const h = Math.round(Math.max(len(q[0], q[3]), len(q[1], q[2])));
  const src = cv.imread(canvas), dst = new cv.Mat();
  const from = cv.matFromArray(4, 1, cv.CV_32FC2, q.flat());
  const to = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, w, 0, w, h, 0, h]);
  const m = cv.getPerspectiveTransform(from, to);
  cv.warpPerspective(src, dst, m, new cv.Size(w, h), cv.INTER_CUBIC);
  const out = canvasOf(w, h); cv.imshow(out, dst);
  [src, dst, from, to, m].forEach(x => x.delete());
  return out;
}

/* ---------- reading the check number ---------- */
function region(c, width, x, y, w, h) {
  const out = canvasOf(width, Math.round(width * (c.height * h) / (c.width * w)));
  const g = out.getContext('2d');
  g.filter = 'grayscale(1)';
  g.drawImage(c, c.width * x, c.height * y, c.width * w, c.height * h, 0, 0, out.width, out.height);
  return out;
}
/* gaussian blur done by hand because Safari ignores canvas filters */
function soften(c, sigma) {
  const g = c.getContext('2d'), img = g.getImageData(0, 0, c.width, c.height), d = img.data, W = c.width, H = c.height;
  const r = Math.ceil(sigma * 2.5), k = Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * sigma * sigma)));
  const sum = k.reduce((a, b) => a + b);
  let a = new Float32Array(W * H), b = new Float32Array(W * H);
  for (let i = 0; i < a.length; i++) a[i] = .299 * d[i * 4] + .587 * d[i * 4 + 1] + .114 * d[i * 4 + 2];
  for (const [dx, dy] of [[1, 0], [0, 1]]) {
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      let v = 0;
      for (let i = -r; i <= r; i++) v += k[i + r] * a[Math.max(0, Math.min(H - 1, y + i * dy)) * W + Math.max(0, Math.min(W - 1, x + i * dx))];
      b[y * W + x] = v / sum;
    }
    [a, b] = [b, a];
  }
  for (let i = 0; i < a.length; i++) d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = a[i];
  g.putImageData(img, 0, 0);
  return c;
}
function rotate(c, deg) {
  const side = deg % 180 !== 0, out = canvasOf(side ? c.height : c.width, side ? c.width : c.height);
  const g = out.getContext('2d');
  g.translate(out.width / 2, out.height / 2); g.rotate(deg * Math.PI / 180);
  g.drawImage(c, -c.width / 2, -c.height / 2);
  return out;
}
// the set length, or a zero-padded 9 or 10 digit number (banks differ)
const isLikely = x => x.length === settings.digits || /^00\d{7,8}$/.test(x);
/* reads the number and turns a sideways or upside-down check upright */
async function readNumber(photo) {
  const worker = await ocrWorker(), n = settings.digits;
  await worker.setParameters({ tessedit_char_whitelist: '0123456789- ', tessedit_pageseg_mode: '11' });
  const turns = photo.height > photo.width ? [270, 90] : [0, 180];
  const tries = turns.map(deg => ({ canvas: deg ? rotate(photo, deg) : photo, votes: new Map(), other: new Map() }));
  const add = (map, x) => map.set(x, (map.get(x) || 0) + 1);
  const read = async (t, r, width) => {
    const text = (await worker.recognize(region(t.canvas, width, ...r))).data.text;
    const found = new Set(text.split(/\s+/).filter(x => /^\d+$/.test(x))); // hyphenated bank codes are skipped
    found.forEach(x => { if (x.length === n) add(t.votes, x); else if (x.length >= 7 && x.length <= 12) add(t.other, x); });
  };
  // check numbers are zero-padded, which helps tell them apart from dates and bank codes
  const score = ([number, count]) => count + (number.startsWith('00') ? 10 : 0);
  const pick = key => tries.flatMap(t => [...t[key]].map(v => ({ t, v }))).sort((a, b) => score(b.v) - score(a.v))[0];
  const done = ({ t, v: [number, count] }, sure) => ({ number, match: sure && count >= 2 && t.votes.size === 1, canvas: t.canvas });
  // top right of each possible direction, then wider areas
  for (const areas of [[[[.68, .05, .17, .09], 900], [[.6, .02, .3, .12], 900], [[.6, .02, .4, .12], 900]],
                       [[[.55, 0, .45, .24], 1600], [[.45, 0, .55, .35], 1600]]]) {
    for (const t of tries) for (const [r, width] of areas) await read(t, r, width);
    const found = pick('votes');
    if (found && done(found, true).match) return done(found, true);
  }
  // striped security digits: read softened copies and let them vote
  for (const t of tries) {
    const votes = new Map([...t.other, ...t.votes]);
    for (const r of [[.6, .02, .3, .12], [.55, 0, .4, .16]]) for (const width of [500, 700]) for (const sigma of [1.3, 1.8]) {
      const text = (await worker.recognize(soften(region(t.canvas, width, ...r), sigma))).data.text;
      new Set(text.split(/\s+/).filter(x => /^\d+$/.test(x) && isLikely(x))).forEach(x => add(votes, x));
    }
    // a dropped digit is the usual mistake, so on a tie the longer number wins
    const best = [...votes].filter(([x]) => isLikely(x)).sort((a, b) => score(b) + b[0].length / 100 - score(a) - a[0].length / 100)[0];
    if (best) return done({ t, v: best }, false); // always "Please check" for this kind
  }
  // a different length than the setting: suggest it, marked "Please check"
  const other = pick('other');
  return other ? done(other, false) : { number: '', match: false, canvas: tries[0].canvas };
}

/* ---------- import: photos or a ZIP, one check at a time ---------- */
let batch = null; // { items, i, saved, skipped: [] }
const isImage = name => /\.(jpe?g|png|webp|bmp|gif)$/i.test(name);
const byName = (a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }); // _2 comes before _10

/* images are only opened when their turn comes, so a big ZIP does not fill the phone's memory */
async function listImages(files) {
  const items = [];
  for (const file of files) {
    if (/\.zip$/i.test(file.name) || /zip/.test(file.type)) {
      const zip = await JSZip.loadAsync(file);
      items.push(...Object.values(zip.files)
        .filter(f => !f.dir && isImage(f.name) && !/(^|\/)(__MACOSX\/|\.)/.test(f.name))
        .map(f => ({ name: f.name.split('/').pop(), load: () => f.async('blob') })).sort(byName));
    } else items.push({ name: file.name, load: async () => file });
  }
  return items;
}
const openPhoto = async blob => { const b = await createImageBitmap(blob); const c = fit(b, b.width, b.height, 2400); b.close(); return c; };

/* an image already cut to the check (CamScanner) must not be cut again at an inner box */
function cornersToUse(photo) {
  const found = findCorners(photo);
  const ratio = Math.max(photo.width, photo.height) / Math.min(photo.width, photo.height);
  if (ratio <= 1.9 || ratio >= 3.6) return found;
  const xs = (found || []).map(p => p[0]), ys = (found || []).map(p => p[1]);
  const covered = found ? (Math.max(...xs) - Math.min(...xs)) * (Math.max(...ys) - Math.min(...ys)) / (photo.width * photo.height) : 0;
  return covered > 0.8 ? found : fullFrame(photo);
}

async function importFiles(files) {
  if (!files.length) return;
  show('<p class="note">Opening files…</p>');
  let items;
  try { items = await listImages(files); } catch { home(); return toast('Cannot open that ZIP. It may be damaged or locked with a password.'); }
  if (!items.length) { home(); return toast('No check images found in that file'); }
  if (items.length === 1) {
    try { return crop(await openPhoto(await items[0].load())); } catch { home(); return toast('Cannot open that photo'); }
  }
  batch = { items, i: 0, saved: 0, skipped: [] };
  nextInBatch();
}

const progress = () => `Check ${batch.i + 1} of ${batch.items.length}`;
async function nextInBatch() {
  if (batch.i >= batch.items.length) return batchDone();
  const item = batch.items[batch.i];
  show(`<p class="note">${progress()}: reading ${esc(item.name)}…</p>`);
  let photo;
  try { photo = await openPhoto(await item.load()); } catch { toast('Cannot open ' + item.name); return skip(); }
  let check = photo;
  try { await loadCV(); const q = cornersToUse(photo); if (q) check = warp(photo, q); } catch { toast('Auto crop is not available'); }
  readAndReview(check, photo);
}
function skip() { batch.skipped.push(batch.items[batch.i].name); batch.i++; nextInBatch(); }

function batchDone() {
  const { saved, skipped, items, i } = batch, left = items.length - i;
  batch = null;
  show(`<h1>${left ? 'Import stopped' : 'Import finished'}</h1>
    <div class="stats">${[[saved, 'Saved'], [skipped.length + left, 'Not saved']].map(([n, l]) => `<div class="stat"><b>${n}</b><span>${l}</span></div>`).join('')}</div>
    ${skipped.length ? `<h2>Skipped</h2><p class="note">${skipped.map(esc).join('<br>')}</p>` : ''}
    <div class="foot"><button class="primary" id="see">See saved checks</button><button class="secondary" id="done">Back to dashboard</button></div>`);
  $('#see').onclick = list;
  $('#done').onclick = home;
}

/* ---------- screens ---------- */
let stopCamera = () => {};
function show(html, tab) {
  if (tab) batch = null;
  stopCamera(); stopCamera = () => {};
  const tabs = [['home', 'Dashboard'], ['list', 'Checks'], ['settings', 'Settings']];
  app.innerHTML = `<div class="screen">${html}</div>` + (tab ? `<nav class="tabs">${tabs.map(([id, label]) =>
    `<button data-tab="${id}" ${id === tab ? 'aria-current="page"' : ''}>${label}</button>`).join('')}</nav>` : '');
  app.querySelectorAll('[data-tab]').forEach(b => b.onclick = () => ({ home, list, settings: prefs }[b.dataset.tab])());
  scrollTo(0, 0);
}
let urls = [];
const urlFor = blob => { const u = URL.createObjectURL(blob); urls.push(u); return u; };
const freeUrls = () => { urls.forEach(URL.revokeObjectURL); urls = []; };
const when = t => new Date(t).toLocaleString('en-PH', { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
const rowHtml = c => `<button class="row" data-id="${c.id}"><img alt="" src="${urlFor(c.blob)}"><b>${esc(c.number)}${c.copy > 1 ? '_' + c.copy : ''}</b><small>${when(c.at)}</small></button>`;
const bindRows = rows => app.querySelectorAll('.row[data-id]').forEach(b => b.onclick = () => detail(rows.find(c => c.id === +b.dataset.id)));

async function home() {
  freeUrls();
  const rows = await allChecks(), now = new Date();
  const today = rows.filter(c => new Date(c.at).toDateString() === now.toDateString()).length;
  const month = rows.filter(c => { const d = new Date(c.at); return d.getMonth() === now.getMonth() && d.getFullYear() === now.getFullYear(); }).length;
  const waiting = rows.filter(c => !c.sent).length;
  show(`<h1>CheckScan</h1>
    <div class="stats">${[[today, 'Scanned today'], [month, 'This month'], [rows.length, 'Total saved'], [waiting, 'Not yet exported']]
      .map(([n, l]) => `<div class="stat"><b>${n}</b><span>${l}</span></div>`).join('')}</div>
    <h2>Latest scans</h2>${rows.slice(0, 4).map(rowHtml).join('') || '<p class="note">No checks yet. Tap Scan check to add your first one.</p>'}
    <div class="foot"><button class="primary" id="scan">Scan check</button>
    <input type="file" accept="image/*,.zip,application/zip,application/x-zip-compressed" id="pick" multiple hidden>
    <button class="secondary" id="import">Use photos or ZIP from phone</button></div>`, 'home');
  bindRows(rows);
  $('#scan').onclick = scan;
  $('#import').onclick = () => $('#pick').click();
  $('#pick').onchange = e => importFiles([...e.target.files]);
}

async function list() {
  freeUrls();
  const rows = await allChecks();
  let picking = false; const chosen = new Set();
  show(`<div class="bar"><h1>Checks</h1><button class="link" id="select">Select</button></div>
    <input class="field" id="find" inputmode="numeric" placeholder="Find a check number" aria-label="Find a check number">
    <div id="rows"></div><div class="foot" id="actions" hidden>
    <button class="primary" id="share">Share as file</button>
    <button class="secondary" id="save">Save JPEG to phone</button>
    <button class="secondary" id="zip">Save as one ZIP</button>
    <button class="secondary danger" id="del">Delete</button></div>`, 'list');
  const visible = () => rows.filter(c => c.number.includes($('#find').value.trim()));
  const picked = () => rows.filter(c => chosen.has(c.id));
  const draw = () => {
    const v = visible();
    $('#rows').innerHTML = !v.length ? '<p class="note">No checks found.</p>' : picking
      ? `<button class="link" id="all">Select all</button>` + v.map(c => `<label class="row"><input type="checkbox" value="${c.id}" ${chosen.has(c.id) ? 'checked' : ''}><b>${esc(fileName(c))}</b><small>${when(c.at)}</small></label>`).join('')
      : v.map(rowHtml).join('');
    if (!picking) return bindRows(rows);
    $('#rows').querySelectorAll('input').forEach(i => i.onchange = () => { i.checked ? chosen.add(+i.value) : chosen.delete(+i.value); update(); });
    if ($('#all')) $('#all').onclick = () => { v.forEach(c => chosen.add(c.id)); draw(); update(); };
  };
  const update = () => {
    $('#actions').hidden = !picking;
    $('#actions').querySelectorAll('button').forEach(b => b.disabled = !chosen.size);
    $('#share').textContent = `Share ${chosen.size} as file`;
  };
  $('#select').onclick = () => { picking = !picking; chosen.clear(); $('#select').textContent = picking ? 'Cancel' : 'Select'; draw(); update(); };
  $('#find').oninput = draw;
  $('#share').onclick = () => share(picked());
  $('#save').onclick = async () => { for (const c of picked()) { download(c.blob, fileName(c)); await new Promise(r => setTimeout(r, 350)); } await markSent(picked()); toast('Saved to Downloads. Check that all files are there.'); };
  $('#zip').onclick = async () => {
    const zip = new JSZip(); picked().forEach(c => zip.file(fileName(c), c.blob));
    download(await zip.generateAsync({ type: 'blob' }), 'checks-' + new Date().toISOString().slice(0, 10) + '.zip');
    await markSent(picked()); toast('ZIP saved to Downloads');
  };
  $('#del').onclick = async () => {
    if (!confirm(`Delete ${chosen.size} check(s)? You cannot undo this.`)) return;
    for (const id of chosen) await tx('readwrite', s => s.delete(id));
    list();
  };
  draw();
}

function download(blob, name) {
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}
async function markSent(rows) { for (const c of rows) { c.sent = true; await tx('readwrite', s => s.put(c)); } }
async function share(rows) {
  const files = rows.map(asFile);
  if (!navigator.canShare || !navigator.canShare({ files }))
    return toast('This phone cannot share these together. Select fewer, or use Save.');
  try { await navigator.share({ files }); await markSent(rows); }
  catch (e) { if (e.name !== 'AbortError') toast('Sharing failed. Try fewer files.'); }
}

function detail(c) {
  show(`<div class="bar"><button class="link" id="back">Back</button></div>
    <h1>${esc(c.number)}</h1><img class="photo" alt="Check ${esc(c.number)}" src="${urlFor(c.blob)}">
    <p class="note">${esc(fileName(c))} · ${when(c.at)}</p>
    <div class="foot"><button class="primary" id="share">Share as file</button>
    <button class="secondary" id="save">Save JPEG to phone</button></div>`);
  $('#back').onclick = list;
  $('#share').onclick = () => share([c]);
  $('#save').onclick = async () => { download(c.blob, fileName(c)); await markSent([c]); toast('Saved to Downloads'); };
}

async function scan() {
  batch = null;
  show(`<div class="camera"><div class="bar"><button class="link" id="close">Close</button><b>Scan check</b><button class="link" id="light">Light</button></div>
    <div class="view"><video id="v" autoplay muted playsinline></video><canvas id="o"></canvas></div>
    <div class="controls"><p id="hint">Starting camera…</p><button class="shutter" id="shot" aria-label="Take photo"></button></div></div>`);
  let stream, timer, done = false;
  stopCamera = () => { done = true; clearTimeout(timer); stream && stream.getTracks().forEach(t => t.stop()); };
  $('#close').onclick = home;
  const v = $('#v'), o = $('#o'), hint = $('#hint');
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 2560 }, height: { ideal: 1440 } }, audio: false });
  } catch { hint.textContent = 'Camera is blocked. Allow camera access, or use a photo from phone.'; return; }
  if (done) return stream.getTracks().forEach(t => t.stop());
  v.srcObject = stream;
  let torch = false;
  $('#light').onclick = async () => {
    try { torch = !torch; await stream.getVideoTracks()[0].applyConstraints({ advanced: [{ torch }] }); }
    catch { toast('Light is not available on this phone'); }
  };
  const grab = () => { const c = canvasOf(v.videoWidth, v.videoHeight); c.getContext('2d').drawImage(v, 0, 0); return c; };
  const take = () => { if (!v.videoWidth) return; const shot = grab(); stopCamera(); crop(shot); };
  $('#shot').onclick = take;
  try { await loadCV(); } catch { hint.textContent = 'Tap the button to take a photo'; return; }
  let last = null, steady = 0;
  const loop = () => {
    if (done) return;
    if (v.videoWidth) {
      const frame = fit(v, v.videoWidth, v.videoHeight, 600), q = findCorners(frame);
      o.width = frame.width; o.height = frame.height;
      const g = o.getContext('2d');
      if (q) {
        g.strokeStyle = '#5ee08a'; g.lineWidth = 4; g.beginPath();
        q.forEach((p, i) => i ? g.lineTo(...p) : g.moveTo(...p)); g.closePath(); g.stroke();
        steady = last && q.every((p, i) => Math.hypot(p[0] - last[i][0], p[1] - last[i][1]) < 10) ? steady + 1 : 0;
        hint.textContent = settings.auto ? 'Hold still' : 'Check found. Tap the button.';
        if (settings.auto && steady >= 5) return take();
      } else { steady = 0; hint.textContent = 'Put one whole check on a dark table'; }
      last = q;
    }
    timer = setTimeout(loop, 200);
  };
  loop();
}

async function readAndReview(check, photo) {
  let result = { number: '', match: false };
  try { result = await readNumber(check); } catch { toast('Could not read. Type the number.'); }
  review(result.canvas || check, result, photo);
}

/* crop automatically; show the 4 corners only if no check is found or the user asks */
async function crop(photo, manual) {
  show(`<p class="note">Finding the check…</p>`);
  let q = fullFrame(photo), cvOk = false, found = null;
  try { await loadCV(); cvOk = true; found = cornersToUse(photo); } catch { toast('Auto crop is not available'); }
  if (found) q = found;
  if (found && !manual) {
    show(`<p class="note">Reading check number…</p>`);
    return readAndReview(warp(photo, q), photo);
  }
  const W = photo.width, H = photo.height, r = Math.max(W, H) / 40;
  show(`<div class="bar"><button class="link" id="back">${batch ? 'Skip check' : 'Retake'}</button><button class="link" id="whole">Use whole photo</button></div>
    <h1>Check the corners</h1><p class="note">Drag the dots so the whole check is inside.</p>
    <div class="cropbox"><img alt="Photo of check" src="${photo.toDataURL('image/jpeg', .9)}">
    <svg viewBox="0 0 ${W} ${H}"><polygon fill="rgba(94,224,138,.15)" stroke="#16a34a" stroke-width="${r / 4}"/>
    ${[0, 1, 2, 3].map(i => `<circle data-i="${i}" r="${r}" fill="#fff" fill-opacity=".8" stroke="#14213d" stroke-width="${r / 4}"/>`).join('')}</svg></div>
    <div class="foot"><button class="primary" id="next">Read check number</button></div>`);
  const svg = $('.cropbox svg'), poly = svg.querySelector('polygon'), dots = [...svg.querySelectorAll('circle')];
  const draw = () => { poly.setAttribute('points', q.join(' ')); dots.forEach((d, i) => { d.setAttribute('cx', q[i][0]); d.setAttribute('cy', q[i][1]); }); };
  dots.forEach(d => {
    d.onpointerdown = e => d.setPointerCapture(e.pointerId);
    d.onpointermove = e => {
      if (!d.hasPointerCapture(e.pointerId)) return;
      const b = svg.getBoundingClientRect(), clamp = (n, m) => Math.max(0, Math.min(m, n));
      q[d.dataset.i] = [clamp((e.clientX - b.left) / b.width * W, W), clamp((e.clientY - b.top) / b.height * H, H)];
      draw();
    };
  });
  draw();
  $('#back').onclick = () => batch ? skip() : scan();
  $('#whole').onclick = () => { q = fullFrame(photo); draw(); };
  $('#next').onclick = async () => {
    $('#next').disabled = true; $('#next').textContent = 'Reading…';
    await readAndReview(cvOk ? warp(photo, q) : photo, photo);
  };
}

function review(check, result, photo) {
  const n = settings.digits;
  show(`${batch ? `<div class="bar"><b>${progress()}</b><button class="link danger" id="stop">Stop</button></div>
    <progress max="${batch.items.length}" value="${batch.i}" aria-label="Checks done"></progress>` : ''}
    <div class="bar"><button class="link" id="retake">${batch ? 'Skip' : 'Retake'}</button><button class="link" id="turn">Rotate</button><button class="link" id="edit">Edit crop</button></div>
    <img class="photo" alt="Cropped check" src="${check.toDataURL('image/jpeg', .9)}">
    <h2><label for="no">Is this check number correct?</label></h2>
    <input class="number" id="no" inputmode="numeric" maxlength="20" value="${esc(result.number)}">
    <div class="verdict"><span>Automatic reading</span>${result.match ? '<span class="ok">Clear</span>' : '<span class="warn">Please check</span>'}</div>
    <p class="warn" id="dup" role="status"></p>
    <p class="note">Always compare with the photo. Tap the number to fix it.</p>
    <div class="foot"><button class="primary" id="next">${!batch ? 'Save and scan next' : batch.i + 1 < batch.items.length ? 'Save and next check' : 'Save and finish'}</button>${batch ? '' : '<button class="secondary" id="done">Save and finish</button>'}</div>`);
  $('#retake').onclick = () => batch ? skip() : scan();
  if (batch) $('#stop').onclick = () => { if (confirm('Stop importing? Checks already saved stay saved.')) batchDone(); };
  // importing the same ZIP twice is easy to do, so say when a number is already saved
  const dup = async () => {
    const number = $('#no').value.trim(), same = (await allChecks()).filter(c => c.number === number);
    if ($('#no')?.value.trim() === number) $('#dup').textContent = same.length ? `Already saved on ${when(same[0].at)}. Saving again makes a copy.` : '';
  };
  $('#no').oninput = dup; dup();
  $('#edit').onclick = () => crop(photo, true);
  $('#turn').onclick = () => review(rotate(check, 90), { number: $('#no').value, match: false }, photo);
  let saving = false;
  const save = async then => {
    const number = $('#no').value.trim();
    if (!/^\d+$/.test(number)) return toast('Type the check number (digits only)');
    if (!isLikely(number) && !confirm(`This number has ${number.length} digits, not ${n}. Save anyway?`)) return;
    if (saving) return; saving = true;
    try {
      const blob = await new Promise(ok => check.toBlob(ok, 'image/jpeg', .92));
      const copy = 1 + Math.max(0, ...(await allChecks()).filter(c => c.number === number).map(c => c.copy));
      const rec = { number, copy, blob, at: Date.now(), sent: false };
      await tx('readwrite', s => s.add(rec));
      toast('Saved ' + fileName(rec)); then();
    } catch { saving = false; toast('Not saved. Phone storage may be full.'); }
  };
  $('#next').onclick = () => save(batch ? () => { batch.saved++; batch.i++; nextInBatch(); } : scan);
  if ($('#done')) $('#done').onclick = () => save(home);
}

const hash = async s => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode('checkscan:' + s)))].map(b => b.toString(16).padStart(2, '0')).join('');

async function prefs() {
  const est = await navigator.storage?.estimate?.();
  show(`<h1>Settings</h1>
    <h2><label for="digits">Digits in a check number</label></h2>
    <input class="field" id="digits" type="number" min="4" max="20" value="${settings.digits}">
    <label class="row"><input type="checkbox" id="auto" ${settings.auto ? 'checked' : ''}> Take photo automatically</label>
    <h2><label for="pin">${settings.pin ? 'Change PIN' : 'Set a PIN lock'} (4 to 8 digits)</label></h2>
    <input class="field" id="pin" type="password" inputmode="numeric" maxlength="8" autocomplete="off">
    <button class="secondary" id="setpin">Save PIN</button>
    ${settings.pin ? '<button class="link danger" id="nopin">Remove PIN</button>' : ''}
    <p class="note">The PIN locks the app screen. It does not encrypt the files. Keep your phone locked too.</p>
    <p class="note">${est ? `Storage used: ${(est.usage / 1048576).toFixed(0)} MB. ` : ''}Checks stay only on this phone. Clearing browser data deletes them, so export often.</p>`, 'settings');
  $('#digits').onchange = e => { const d = +e.target.value; if (d >= 4 && d <= 20) localStorage.setItem('digits', d); };
  $('#auto').onchange = e => localStorage.setItem('auto', e.target.checked ? 'on' : 'off');
  $('#setpin').onclick = async () => {
    const p = $('#pin').value;
    if (!/^\d{4,8}$/.test(p)) return toast('Use 4 to 8 digits');
    localStorage.setItem('pin', await hash(p)); toast('PIN saved'); prefs();
  };
  if ($('#nopin')) $('#nopin').onclick = () => { localStorage.removeItem('pin'); prefs(); };
}

function lock() {
  show(`<h1>CheckScan</h1><h2><label for="pin">Enter PIN</label></h2>
    <input class="number" id="pin" type="password" inputmode="numeric" maxlength="8" autocomplete="off">
    <div class="foot"><button class="primary" id="go">Unlock</button></div>`);
  $('#go').onclick = async () => (await hash($('#pin').value)) === settings.pin ? home() : toast('Wrong PIN');
}

/* ---------- start ---------- */
if ('serviceWorker' in navigator) {
  navigator.serviceWorker.register('sw.js').then(() => navigator.serviceWorker.ready).then(() => {
    if (!localStorage.getItem('offlineTold')) { toast('Ready to work offline'); localStorage.setItem('offlineTold', '1'); }
  }).catch(() => toast('Offline setup failed. Open again with internet.'));
}
navigator.storage?.persist?.();
settings.pin ? lock() : home();

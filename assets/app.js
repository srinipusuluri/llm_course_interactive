/* MLPath: static ML, Deep Learning & LLMs course portal. Data lives in data/lectures.json;
   videos, slides and documents stay in Google Drive; lab code lives in code/. */
const REPO = 'https://github.com/srinipusuluri/llm_course_interactive';
const COURSE_FILES = [
  ['Lab workbook (PDF)', '1uLyn5ELtJQbR4_AiMuJlMD-bljqvl9mk'],
  ['Lab workbook (Word)', '13YHesEJadktuu4piTyYjo3hZhegihFBy'],
  ['Narration scripts (PDF)', '1UCaJ79fmGxEJrJOCgcAn10vJmYAvcmAi'],
  ['Narration scripts (Word)', '1xgUEcv17cwK98_NfsJjGSR8SSN3AEXSF'],
];
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const driveView = (id) => `https://drive.google.com/file/d/${id}/view`;
const drivePreview = (id) => `https://drive.google.com/file/d/${id}/preview`;
const link = (href, title, sub) => `<a class="asset" href="${esc(href)}" target="_blank" rel="noopener"><span><strong>${esc(title)}</strong><span>${esc(sub)}</span></span><span class="dl">↗</span></a>`;
let LECTURES = [];
let current = null;

function render(q = '') {
  const words = q.toLowerCase().split(/\s+/).filter(Boolean);
  const hits = LECTURES.filter((l) => words.every((w) => `${l.title} ${l.sectionTitle} ${l.description}`.toLowerCase().includes(w)));
  const sections = [...new Set(hits.map((l) => l.section))];
  $('#curriculumBody').innerHTML = sections.map((n) => {
    const items = hits.filter((l) => l.section === n);
    return `<div class="sec-block"><div class="sec-head"><span class="sec-num">Section ${n}</span><h3>${esc(items[0].sectionTitle)}</h3><span class="meta">${items.length} lessons</span></div>
      <div class="cards">${items.map((l) => `<button class="card ${l.drive ? '' : 'soon'}" data-lec="${l.lec}" ${l.drive ? '' : 'disabled'}>
        <div class="card-top"><span class="card-num">L${String(l.lec).padStart(2, '0')}</span><span class="card-badges">${l.drive ? '<span class="badge video">video</span><span class="badge ppt">slides</span>' : ''}${l.code ? '<span class="badge lab">lab</span>' : ''}</span></div>
        <h4>${esc(l.title)}</h4><p>${esc(l.description)}</p>
        <div class="card-foot"><span>${esc(l.duration)}</span><span class="go">${l.drive ? 'open →' : 'coming soon'}</span></div></button>`).join('')}</div></div>`;
  }).join('');
  $('#resultCount').textContent = `${hits.length} of ${LECTURES.length} lessons`;
}

async function openLesson(lec) {
  const l = LECTURES.find((x) => x.lec === lec);
  if (!l || !l.drive) return;
  current = l;
  const d = l.drive;
  const codeUrl = `${REPO}/tree/main/code/${l.key}`;
  $('#viewerCrumbs').textContent = `Section ${l.section} · ${l.sectionTitle} · Lecture ${l.lec} of ${LECTURES.length}`;
  $('#viewerTitle').textContent = l.title;
  const tabs = [['slides', 'Slides'], ...(l.code ? [['lab', 'Lab']] : []), ['files', 'Files']];
  $('#viewerMain').innerHTML = `
    <div class="video-shell"><iframe src="${drivePreview(d.video)}" title="${esc(l.title)} video" allow="autoplay; fullscreen" allowfullscreen></iframe></div>
    <div class="tabs" role="tablist">${tabs.map(([k, t], i) => `<button class="tab" role="tab" data-tab="${k}" aria-selected="${i === 0}">${t}</button>`).join('')}</div>
    <div class="tabpanel" data-panel="slides"><iframe class="slides-frame" src="${drivePreview(d.pptx)}" title="Slides" loading="lazy"></iframe></div>
    ${l.code ? `<div class="tabpanel" data-panel="lab" hidden>
      <div class="asset-list">${link(codeUrl, 'Open this lab on GitHub', `code/${l.key}`)}</div>
      <div class="ts-bar"><button class="btn btn-ghost btn-sm" data-load="starter">Starter</button><button class="btn btn-ghost btn-sm" data-load="solution">Solution</button><button class="btn btn-primary btn-sm" id="runBtn">▶ Run Python</button></div>
      <textarea class="ts-code" id="code" spellcheck="false" aria-label="Python code"></textarea>
      <pre class="ts-out" id="out">Output appears here.</pre></div>` : ''}
    <div class="tabpanel" data-panel="files" hidden><div class="asset-list">
      ${link(driveView(d.pptx), 'Slide deck (.pptx)', 'Google Drive')}
      ${d.labZip ? link(driveView(d.labZip), 'Lab files (.zip)', 'Google Drive') : ''}
      ${l.code ? link(`${REPO}/blob/main/code/${l.key}/README.md`, 'Lab guide', 'GitHub') : ''}
      ${link(driveView(d.script), 'Narration script (.md)', 'Google Drive')}
    </div></div>`;
  $('#viewerSide').innerHTML = `<h4>About this lesson</h4><p>${esc(l.description)}</p>
    <div class="asset-list">${l.code ? link(codeUrl, 'Lab code on GitHub', l.key) : ''}${link(driveView(d.video), 'Video in Google Drive', 'Use if the player is blank')}</div>`;
  $('#viewerPrev').disabled = l.lec === 1;
  $('#viewerNext').disabled = l.lec === LECTURES.length;
  $('.viewer-body').scrollTop = 0;
  if (!$('#viewer').open) $('#viewer').showModal();
  if (l.code) loadCode(l, 'starter');
}

async function loadCode(l, which) {
  const box = $('#code');
  try {
    const r = await fetch(`code/${l.key}/${l.key}_lab_${which}.py`);
    if (!r.ok) throw new Error(r.status);
    box.value = await r.text();
  } catch (e) { box.value = `# Could not load the ${which} file (${e.message}).`; }
}

/* ---------- Python runner (Pyodide in a Web Worker) ---------- */
let worker = null;
function newWorker() { worker = new Worker('assets/py-worker.js'); return worker; }

function execute(code, onStatus) {
  const w = worker || newWorker();
  return new Promise((resolve) => {
    const lines = [];
    let timer = null;
    const finish = (extra = []) => {
      clearTimeout(timer); w.onmessage = null; w.onerror = null;
      resolve([...lines, ...extra].join('\n'));
    };
    const kill = (msg) => { w.terminate(); worker = null; finish([msg]); };
    w.onmessage = (e) => {
      const m = e.data;
      if (m.status) {
        onStatus(m.status);
        clearTimeout(timer);
        // loading Python and packages can be slow on the first run; the code itself gets 30 seconds
        timer = setTimeout(() => kill(m.status === 'Running…' ? 'Stopped after 30 seconds.' : 'Stopped: Python took too long to load. Check your connection and try again.'), m.status === 'Running…' ? 30000 : 120000);
      } else if (m.out !== undefined) lines.push(m.out);
      else if (m.done) finish();
    };
    w.onerror = (e) => kill(e.message || 'The Python runner stopped.');
    w.postMessage({ code });
  });
}

async function run() {
  const out = $('#out'), btn = $('#runBtn');
  btn.disabled = true;
  out.textContent = 'Starting Python… (the first run downloads Python and NumPy or scikit-learn, so it takes a little while)';
  try {
    const result = await execute($('#code').value, (s) => { if (s !== 'Running…') out.textContent = s; });
    out.textContent = result || '(no output)';
  } catch (e) { out.textContent = `Could not run: ${e.message}`; }
  btn.disabled = false;
}

function closeLesson() { $('#viewerMain').innerHTML = ''; }  // also stops the video

async function boot() {
  const theme = (() => { try { return localStorage.getItem('mlpath.theme'); } catch { return null; } })();
  if (theme) document.documentElement.dataset.theme = theme;
  $('#themeBtn').onclick = () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('mlpath.theme', next); } catch {}
  };
  $('#courseFiles').innerHTML = COURSE_FILES.map(([t, id]) => link(driveView(id), t, 'Google Drive')).join('');
  LECTURES = await (await fetch('data/lectures.json')).json();
  const ready = LECTURES.filter((l) => l.drive);
  $('#readyNote').textContent = 'Watch, read the slides, then do the lab.';
  render();
  $('#searchInput').oninput = (e) => render(e.target.value);
  $('#startBtn').onclick = () => openLesson(ready[0].lec);
  $('#viewerPrev').onclick = () => openLesson(current.lec - 1);
  $('#viewerNext').onclick = () => openLesson(current.lec + 1);
  $('#viewerClose').onclick = () => $('#viewer').close();
  $('#viewer').addEventListener('close', closeLesson);
  document.addEventListener('click', (e) => {
    const card = e.target.closest('.card[data-lec]');
    if (card) return openLesson(Number(card.dataset.lec));
    const tab = e.target.closest('.tab');
    if (tab) {
      document.querySelectorAll('.tab').forEach((t) => t.setAttribute('aria-selected', t === tab));
      document.querySelectorAll('.tabpanel').forEach((p) => { p.hidden = p.dataset.panel !== tab.dataset.tab; });
    }
    const load = e.target.closest('[data-load]');
    if (load) loadCode(current, load.dataset.load);
    if (e.target.closest('#runBtn')) run();
  });
}
boot();

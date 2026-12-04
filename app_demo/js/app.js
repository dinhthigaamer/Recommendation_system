// Home page reads the real API (backend/bookrec/api.py); books come from each stream's payload.books.
const nf = new Intl.NumberFormat('vi-VN');
const view = document.getElementById('view');
// flags: the ablation switches sent with the stream-1 rerun; critic and revision are not built yet, so they stay false.
const state = { user: null, page: 'login', home: null, runs: {}, gen: 0, error: '', rerun: null, nfm: null, fbBusy: false,
  flags: { use_profiler: true, use_planner: true, use_verifier: true, use_critic: false, use_revision: false } };
let rerunGen = 0;

const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const short = t => String(t ?? '').replace(/\s*\([^)]*\)\s*$/, '');
const hash = s => { let h = 7; for (const ch of String(s)) h = (h * 31 + ch.codePointAt(0)) | 0; return Math.abs(h); };
const names = a => Array.isArray(a) ? a.join(', ') : String(a ?? '');
const first = a => names(a).split(',')[0].trim();
const stars = n => '★'.repeat(n);
// Web content is untrusted (spec:266): only absolute https links become hrefs.
const safeUrl = u => { try { const x = new URL(String(u)); return x.protocol === 'https:' ? x.href : ''; } catch { return ''; } };
const json = v => esc(JSON.stringify(v, null, 2));

async function api(path, body) {
  let r;
  try {
    r = await fetch(path, body === undefined ? undefined : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  } catch { throw new Error('Không kết nối được máy chủ.'); }
  if (r.status >= 400) {
    const d = await r.json().catch(() => ({}));
    throw new Error(`Lỗi ${r.status}: ${typeof d.detail === 'string' ? d.detail : 'yêu cầu không thực hiện được.'}`);
  }
  return r.json();
}

function cover(title, author, size) {
  const who = first(author).split(' ').pop();
  return `<div class="cover c${hash(title) % 8}${size ? ' ' + size : ''}" aria-hidden="true"><span class="cv-t" lang="en">${esc(short(title))}</span><span class="cv-a">${esc(who)}</span></div>`;
}
const row = (card, body, open) => `<div class="row">${cover(card.title, card.authors, 'sm')}<div class="row-body"><button class="title-btn" ${open}>${esc(short(card.title))}</button><span class="author">${esc(names(card.authors))}</span>${body}</div></div>`;
const tile = (h, extra) => `<div class="tile">${cover(h.title, h.authors)}<span class="t">${esc(short(h.title))}</span><span class="m">${extra}</span></div>`;
const step = (n, title, tags, body) => `<li class="step"><span class="dot">${esc(n)}</span><div class="step-body"><div class="step-title"><b>${title}</b>${tags}</div>${body}</div></li>`;
const chips = (list, cls = '') => list.length ? `<div class="chips">${list.map(x => `<span class="chip ${cls}">${esc(x)}</span>`).join('')}</div>` : '';
const wfUrl = run => `workflow/?user=${state.user}${run ? `&run=${encodeURIComponent(run)}` : ''}`;

/* ---------- login ---------- */
function renderLogin(users) {
  view.innerHTML = `<div class="login">
    <div class="head"><div><span class="eyebrow">Bản demo · dữ liệu Goodbooks-10k + mô tả đã crawl</span><h1>Đăng nhập</h1>
      <p>Chọn một tài khoản demo. Mỗi tài khoản là một độc giả thật trong <span class="num">ratings.csv</span>; lịch sử chấm điểm của họ là đầu vào cho các luồng gợi ý.</p></div></div>
    ${state.error ? `<p class="note" role="alert">${esc(state.error)}</p>` : ''}
    <div class="accounts">${users.map((u, i) => `<button class="account" data-login="${u.id}">
      <span class="avatar" style="background:var(--c${[4, 1, 0][i % 3]})">#${String(u.id).slice(-2)}</span>
      <span><b>Độc giả #${u.id}</b><span class="num note">${u.n} lượt chấm · TB ${Number(u.mean).toFixed(2)}★</span></span>
      <span class="go">Đăng nhập</span></button>`).join('')}</div></div>`;
}

/* ---------- lanes ---------- */
const STATUS_VI = { ok: 'xong', fallback: 'dự phòng', skipped: 'bỏ qua', error: 'lỗi', running: 'đang chạy' };
const KIND = { llm: 'LLM', tool: 'tool' };
const FIT_VI = { strong: 'rất hợp', ok: 'hợp', weak: 'yếu' };

function stepRow(s) {
  const tags = `<span class="tag">${KIND[s.kind] || 'code'}</span>${s.agent ? `<span class="tag plain">${esc(s.agent)}</span>` : ''}`
    + `<span class="tag st st-${esc(s.status)}">${esc(STATUS_VI[s.status] || s.status)}</span><span class="tag plain">${s.ms ?? 0} ms</span>`
    + (s.tokens_in || s.tokens_out ? `<span class="tag plain">${nf.format(s.tokens_in)} → ${nf.format(s.tokens_out)} token</span>` : '');
  const io = [['Đầu vào', s.input], ['Đầu ra', s.output]].filter(([, v]) => v != null).map(([k, v]) => `<div class="eyebrow">${k}</div><pre class="code io-json">${json(v)}</pre>`).join('');
  return step(s.step, esc(s.step), tags, `${s.error ? `<p class="note">${esc(s.error)}</p>` : ''}<details><summary>Đầu vào và đầu ra</summary>${io}</details>`);
}

const ranksOf = x => Object.entries(x.ranks || {}).map(([m, r]) => `${m} #${r}`);

function lane(no, cls, title, kind, s, body) {
  const d = state.runs[no], run = d?.run?.run_id || s.payload?.run_id;
  const labels = [...new Set([...(s.payload?.labels || []), ...(s.saved ? ['kết quả lưu sẵn'] : [])])];
  const live = s.running ? '<span class="note" role="status">Đang chạy…</span>' : '';
  return `<article class="lane ${cls}" aria-labelledby="lane${no}">
    <div class="lane-head"><span class="lane-no">${no}</span><div><h2 id="lane${no}">${title}</h2><span class="kind">${kind}</span>
      ${run ? ` <a class="note" href="${esc(wfUrl(run))}" target="_blank" rel="noopener">Xem sơ đồ</a>` : ''}</div></div>
    ${labels.length || live ? `<div class="chips">${labels.map(l => `<span class="chip k">${esc(l)}</span>`).join('')}${live}</div>` : ''}${body}</article>`;
}

function blocks(input, steps, out) {
  return `<div class="block"><span class="eyebrow">Đầu vào</span><div class="io">${input}</div></div>
    <div class="block"><span class="eyebrow">Các bước</span>${steps.length ? `<ol class="steps">${steps.map(stepRow).join('')}</ol>` : '<span class="note">Chưa có bước nào.</span>'}</div>
    <div class="block"><span class="eyebrow">Đầu ra</span>${out}</div>`;
}

const stepOut = (d, name) => d?.steps.find(x => x.step === name)?.output;

const REASONS = [['off_taste', 'Không đúng gu'], ['violates_request', 'Không đúng yêu cầu'], ['duplicate_feel', 'Giống cuốn khác'], ['already_known', 'Đã biết rồi']];

function fbBtn(no, id) {
  const k = `${no}:${id}`, on = state.nfm === k, off = fbLocked() ? 'disabled' : '';
  return `<div class="fb"><button class="btn sm" data-nfm="${k}" aria-expanded="${on}" ${off}>Không hợp với tôi</button>`
    + (on ? `<div class="reasons" role="group" aria-label="Lý do">${REASONS.map(([r, t]) => `<button class="btn sm" data-reason="${r}" data-bk="${+id}" ${off}>${t}</button>`).join('')}</div>` : '') + '</div>';
}

function outRows(p, extra, no) {
  if (!p) return '<span class="note">Chưa có kết quả.</span>';
  return `<div class="rows">${p.items.map(x => p.books[x.b] ? row(p.books[x.b], extra(x) + (no ? fbBtn(no, x.b) : ''), `data-book="${+x.b}"`) : '').join('')}</div>`;
}

const FLAGS = [['use_profiler', 'Profiler'], ['use_planner', 'Planner', 'Chỉ áp dụng cho tìm kiếm'], ['use_verifier', 'Verifier'],
  ['use_critic', 'Critic', 'sau mốc cắt'], ['use_revision', 'Vòng sửa', 'sau mốc cắt']];
const busy1 = () => !!(state.rerun?.busy || state.home.streams.s1.running);
// Feedback reruns stream 3 on the server, so it waits for any s1 or s3 run.
const fbLocked = () => state.fbBusy || !state.home || busy1() || !!state.home.streams.s3.running;
const rerunBtn = (no, busy) => `<button class="btn" data-rerun="${no}" ${busy ? 'disabled' : ''}>Chạy lại</button>`;

function flagPanel() {
  const boxes = FLAGS.map(([k, t, why]) => `<label class="flag${why ? ' off' : ''}"${why ? ` title="${esc(why)}"` : ''}><input type="checkbox" data-flag="${k}" ${state.flags[k] ? 'checked' : ''} ${why ? 'disabled' : ''}> ${t}${why === 'sau mốc cắt' ? ` <span class="note">(${why})</span>` : ''}</label>`).join('');
  return `<fieldset class="flags"><legend class="eyebrow">Bật hoặc tắt agent</legend>${boxes}
    <div class="chips">${rerunBtn(1, busy1())}${state.rerun ? '<button class="btn" data-rerun="reset">Về kết quả mặc định</button>' : ''}</div></fieldset>`;
}

function lane1(s0) {
  const rr = state.rerun, d = rr ? rr.d : state.runs[1];
  // A flag run never overwrites the snapshot, so its result comes from the run detail.
  const p = rr ? (!rr.busy && d?.output?.items ? { ...d.output, labels: [...(d.output.labels || []), 'chạy lại với cờ đã chọn'] } : null) : s0.payload;
  const s = rr ? { ...s0, payload: p, saved: false, running: rr.busy || s0.running } : s0;
  const n = stepOut(d, 'S0')?.ratings ?? state.home.history.length, pr = p?.profile;
  const input = `<span><b class="num">${n}</b> lượt chấm của độc giả #${state.user}</span>`
    + (pr ? `<p class="summary">${esc(pr.summary)} <span class="note">(hồ sơ: ${p.profile_kind === 'llm' ? 'LLM' : 'mã'})</span></p>`
      + chips(pr.facets.filter(f => f.polarity === 'like').map(f => f.label)) + chips(pr.facets.filter(f => f.polarity === 'avoid').map(f => f.label), 'x') : '');
  const out = outRows(p, x => `<div class="score"><span class="badge">${esc(FIT_VI[x.fit] || x.fit)}</span><span class="num">điểm ${Number(x.final).toFixed(3)}</span></div>
    <p class="why">${esc(x.reason)}</p>${chips(x.matched_facets || [])}${chips(ranksOf(x), 'k')}`, 1);
  return lane(1, 'l1', 'Theo sở thích', 'LLM agent trích sở thích → lọc kho theo domain', s, flagPanel() + blocks(input, d?.steps || [], out));
}

function lane2(s) {
  const p = s.payload, d = state.runs[2], w1 = d?.steps.find(x => x.step === 'W1')?.input;
  const facets = w1?.facets || [];
  const input = `<span class="note">Ngày chạy: <b class="num">${esc(w1?.today || '—')}</b></span>`
    + (facets.length ? `<span class="note">${facets.length} sở thích dùng để tìm:</span>${chips(facets.map(f => f.label))}` : '<span class="note">Chưa có sở thích nào.</span>');
  const items = p?.items || [];
  const rows = items.map((x, i) => {
    const f = x.find, href = safeUrl(f.url);
    return row({ title: f.title, authors: f.author }, `<div class="score">${x.fit ? `<span class="badge">${esc(FIT_VI[x.fit] || x.fit)}</span>` : ''}<span class="num">${f.year ? esc(f.year) : ''}</span></div>
      <p class="why">${esc(x.reason)}</p><blockquote>${esc(f.snippet)}</blockquote>${chips(f.matched_facet ? [f.matched_facet] : [])}
      ${href ? `<a class="note" href="${esc(href)}" target="_blank" rel="noopener noreferrer">${esc(new URL(href).hostname)}</a>` : '<span class="note">Không có liên kết hợp lệ</span>'}`, `data-web="${i}"`);
  }).join('');
  const qs = (p?.queries || []).map(q => `<li><span class="num">${esc(q.query)}</span> <span class="note">· ${esc(q.results_used)} nguồn tìm được</span></li>`).join('');
  const out = (qs ? `<ul class="note">${qs}</ul>` : '') + (items.length ? `<div class="rows">${rows}</div>` : '<span class="note">Chưa có kết quả web</span>')
    + (p?.dropped?.length ? `<details><summary>${p.dropped.length} kết quả bị loại</summary><ul class="note">${p.dropped.map(x => `<li>${esc(x)}</li>`).join('')}</ul></details>` : '');
  return lane(2, 'l2', 'Từ web', 'LLM agent tìm trên web → code lọc → LLM kiểm tra độ hợp', s, `<div class="chips">${rerunBtn(2, s.running)}</div>` + blocks(input, d?.steps || [], out));
}

function lane3(s) {
  const p = s.payload, d = state.runs[3], n = stepOut(d, 'C0')?.ratings ?? state.home.history.length;
  const models = Object.keys(stepOut(d, 'C1')?.tools || {});
  const input = `<span><b class="num">${n}</b> lượt chấm của độc giả #${state.user}</span><span class="note">${models.length} mô hình tham gia:</span>${chips(models)}`;
  const out = outRows(p, x => `<div class="score"><span class="num">RRF ${Number(x.rrf_norm).toFixed(3)}</span></div>
    ${chips(ranksOf(x), 'k')}<p class="why">${esc(x.reason)}</p>`, 3);
  return lane(3, 'l3', 'Thuật toán ML', 'Năm mô hình cổ điển, hợp nhất bằng RRF, không dùng LLM', s, blocks(input, d?.steps || [], out));
}

/* ---------- home ---------- */
function overlap(h) {
  const [a, b] = [1, 3].map(n => h.streams['s' + n].payload), ids = new Set((b?.items || []).map(x => x.b));
  const shared = (a?.items || []).filter(x => ids.has(x.b) && a.books[x.b]);
  return `<section class="panel"><span class="eyebrow">Giao nhau giữa các luồng</span>${shared.length
    ? `<div class="chips">${shared.map(x => `<button class="title-btn" data-book="${+x.b}">${esc(short(a.books[x.b].title))}</button><span class="chip k">luồng 1 và 3</span>`).join('')}</div>`
    : '<p class="muted">Không cuốn nào xuất hiện ở cả luồng 1 và luồng 3.</p>'}</section>`;
}

function renderHome() {
  if (state.page !== 'home') return;
  const h = state.home;
  view.innerHTML = `
  <section><div class="head"><div><span class="eyebrow">Độc giả #${state.user}</span><h1>Gợi ý cho bạn</h1>
    <p>Mỗi cột hiện đầu vào, các bước đã chạy và sách mà luồng đó trả về.</p></div></div>
    ${state.error ? `<p class="note" role="alert">${esc(state.error)}</p>` : ''}</section>
  <div class="lanes">${lane1(h.streams.s1)}${lane2(h.streams.s2)}${lane3(h.streams.s3)}</div>
  ${overlap(h)}
  <section><div class="head"><h2>Dữ liệu đầu vào: lịch sử chấm</h2><span class="muted">${h.history.length} cuốn</span></div>
    <div class="shelf">${h.history.map(x => tile(x, `<span class="star">${stars(x.rating)}</span>`)).join('')}</div></section>`;
}

const sleep = ms => new Promise(r => setTimeout(r, ms));
const BUSY = new Set(['running', 'queued']);

// Poll one run each second until it ends, then reload the home screen.
async function poll(gen, no, runId) {
  try {
    for (;;) {
      const d = await api(`/api/runs/${runId}`);
      if (gen !== state.gen) return;
      if (d.steps.length) state.runs[no] = d;
      if (!BUSY.has(d.run.status)) return loadHome();
      renderHome();
      await sleep(1000);
      if (gen !== state.gen) return;
    }
  } catch (e) { if (gen === state.gen) { state.error = e.message; renderHome(); } }
}

async function rerun1() {
  if (busy1()) return;
  const id = ++rerunGen;
  state.rerun = { d: null, busy: true }; state.error = '';
  renderHome();
  try {
    const { run_id } = await api('/api/runs', { user_id: state.user, stream: 's1', flags: state.flags });
    for (;;) {
      const d = await api(`/api/runs/${run_id}`);
      if (id !== rerunGen) return;
      if (d.steps.length) state.rerun.d = d;
      if (!BUSY.has(d.run.status)) {
        state.rerun.busy = false;
        if (d.run.status === 'failed') state.error = 'Lần chạy lại thất bại.';
        return renderHome();
      }
      renderHome();
      await sleep(1000);
      if (id !== rerunGen) return;
    }
  } catch (e) { if (id === rerunGen) { state.rerun = null; state.error = e.message; renderHome(); } }
}

async function rerun2() {
  if (state.home.streams.s2.running) return;
  try { await api('/api/runs', { user_id: state.user, stream: 's2' }); } catch (e) { state.error = e.message; return renderHome(); }
  loadHome(); // the default-flag run shows up as streams.s2.running and loadHome polls it
}

// Redraw lanes 1 and 3 from the feedback result; s3_rerun_failed means the feedback was kept but lane 3 is stale.
async function sendFeedback(body) {
  if (fbLocked()) return false;
  state.fbBusy = true; state.nfm = null; state.error = '';
  if (state.page === 'home' && state.home) renderHome();
  try {
    const r = await api('/api/feedback', { user_id: state.user, ...body });
    rerunGen++; state.rerun = null;
    const h = state.home;
    if (h) {
      if (r.s1) { h.streams.s1.payload = r.s1; h.streams.s1.saved = false; }
      if (r.s3) { h.streams.s3.payload = r.s3; h.streams.s3.saved = false; state.runs[3] = await api(`/api/runs/${r.s3.run_id}`).catch(() => undefined); }
    }
    if (r.s3_rerun_failed) state.error = 'Đã ghi nhận phản hồi, nhưng luồng 3 chạy lại thất bại nên cột 3 chưa cập nhật.';
  } catch (e) { state.error = e.message; }
  const ok = !state.error || state.error.startsWith('Đã ghi nhận');
  state.fbBusy = false;
  if (state.page === 'home' && state.home) renderHome();
  return ok;
}

async function loadHome() {
  const gen = ++state.gen;
  state.error = '';
  try {
    const h = await api(`/api/home/${state.user}`);
    if (gen !== state.gen) return;
    const runs = {};
    await Promise.all([1, 2, 3].map(async no => {
      const s = h.streams['s' + no], id = s.running || s.payload?.run_id;
      if (id) runs[no] = await api(`/api/runs/${id}`).catch(() => undefined); // column shows without steps
    }));
    if (gen !== state.gen) return;
    state.home = h; state.runs = runs;
    renderHome();
    [1, 2, 3].forEach(no => { const id = h.streams['s' + no].running; if (id) poll(gen, no, id); });
  } catch (e) { if (gen === state.gen) { state.error = e.message; state.home ? renderHome() : state.page === 'home' && (view.innerHTML = `<p class="note" role="alert">${esc(e.message)}</p>`); } }
}

/* ---------- search ---------- */
const search = { q: '', err: '', run: null, gen: 0, busy: false };
const resetSearch = () => { search.gen++; Object.assign(search, { q: '', err: '', run: null, busy: false }); };
const PLAN_GROUPS = [['Phải có', 'must', ''], ['Nên có', 'should', ''], ['Tránh', 'avoid', 'x']];

function planView(pl, labels) {
  return `<section class="panel plan"><span class="eyebrow">Hệ thống hiểu yêu cầu như sau</span>
    ${labels.length ? `<div class="chips">${labels.map(l => `<span class="chip k">${esc(l)}</span>`).join('')}</div>` : ''}
    ${PLAN_GROUPS.map(([t, k, c]) => `<div><span class="note">${t}</span>${chips(pl[k] || [], c) || '<span class="note"> không có</span>'}</div>`).join('')}
    ${pl.assumptions?.length ? `<div><span class="note">Giả định</span><ul class="note">${pl.assumptions.map(a => `<li>${esc(a)}</li>`).join('')}</ul></div>` : ''}</section>`;
}

function drawSearch() {
  const el = document.getElementById('search-out');
  if (!el) return;
  document.getElementById('search-err').textContent = search.err;
  document.getElementById('search-go').disabled = search.busy;
  const d = search.run, pl = stepOut(d, 'Q1'), p = stepOut(d, 'Q7');
  const labels = p?.labels || (d?.steps.find(x => x.step === 'Q1')?.status === 'fallback' ? ['không phân tích được yêu cầu'] : []);
  el.innerHTML = (search.busy ? '<p class="note" role="status">Đang chạy…</p>' : '') + (pl ? planView(pl, labels) : '')
    + (d ? `<div class="block"><span class="eyebrow">Các bước</span><ol class="steps">${d.steps.map(stepRow).join('')}</ol></div>` : '')
    + (p ? `<div class="block"><span class="eyebrow">Sách tìm được</span>${outRows(p, x => `<div class="score"><span class="badge">${esc(FIT_VI[x.fit] || x.fit || '')}</span><span class="num">điểm ${Number(x.final).toFixed(3)}</span></div>
      <p class="why">${esc(x.reason)}</p>${chips(x.matched_facets || [])}${chips(ranksOf(x), 'k')}`)}</div>` : '');
}

function renderSearch() {
  view.innerHTML = `<section><div class="head"><div><span class="eyebrow">Độc giả #${state.user}</span><h1>Tìm sách</h1>
    <p>Mô tả cuốn sách bạn muốn. Hệ thống hiện cách hiểu yêu cầu trước, rồi mới đến sách.</p></div></div>
    <form class="controls" id="search-form"><input name="q" type="search" maxlength="500" aria-label="Yêu cầu tìm sách" placeholder="Ví dụ: tiểu thuyết giả tưởng có rồng, không lãng mạn" value="${esc(search.q)}">
      <button class="btn" id="search-go" type="submit">Tìm</button></form>
    <p class="note" id="search-err" role="alert"></p></section><div id="search-out"></div>`;
  drawSearch();
}

async function runSearch(q) {
  const gen = ++search.gen;
  Object.assign(search, { q, err: '', run: null, busy: true });
  drawSearch();
  try {
    const { run_id } = await api('/api/runs', { user_id: state.user, stream: 'search', query: q });
    for (;;) {
      const d = await api(`/api/runs/${run_id}`);
      if (gen !== search.gen) return;
      if (d.steps.length) search.run = d;
      if (!BUSY.has(d.run.status)) {
        search.busy = false;
        if (d.run.status === 'failed') search.err = 'Lần tìm kiếm thất bại. Hãy thử lại.';
        return drawSearch();
      }
      drawSearch();
      await sleep(1000);
      if (gen !== search.gen) return;
    }
  } catch (e) { if (gen === search.gen) { search.busy = false; search.err = e.message; drawSearch(); } }
}

function go(page) {
  if (state.user === null) return;
  closeDrawer();
  state.page = page; renderTop();
  if (page === 'search') renderSearch();
  else if (state.home) renderHome();
  else { view.innerHTML = '<p class="note" role="status">Đang tải…</p>'; loadHome(); }
}

/* ---------- drawer ---------- */
const drawer = document.getElementById('drawer');
let opener = null;
function showDrawer(html) {
  if (drawer.hidden) opener = document.activeElement;
  drawer.innerHTML = `<button class="backdrop" data-close aria-label="Đóng"></button><div class="sheet" role="dialog" aria-modal="true" aria-labelledby="bk-title"><button class="btn close" data-close>Đóng</button>${html}</div>`;
  drawer.hidden = false;
  drawer.querySelector('.close').focus();
  document.body.style.overflow = 'hidden';
}
function closeDrawer() {
  if (drawer.hidden) return;
  drawer.hidden = true; drawer.innerHTML = ''; document.body.style.overflow = '';
  opener?.focus?.();
}

function openBook(id) {
  const b = [...[1, 3].map(n => state.home?.streams['s' + n].payload?.books?.[id]), stepOut(search.run, 'Q7')?.books?.[id]].find(Boolean);
  if (!b) return;
  showDrawer(`<div class="book-head">${cover(b.title, b.authors, 'lg')}<div style="display:grid;gap:10px;align-content:start;min-width:0">
      <h2 id="bk-title">${esc(short(b.title))}</h2><dl class="meta"><dt>Tác giả</dt><dd>${esc(names(b.authors))}</dd></dl></div></div>
    ${chips(b.genres || [])}${b.description ? `<p class="desc">${esc(b.description)}</p>` : ''}
    <section><span class="eyebrow">Chấm điểm cuốn này</span><div class="rate" role="group" aria-label="Chấm điểm">${[1, 2, 3, 4, 5].map(n => `<button class="btn star-btn" data-rate="${n}" data-bk="${+id}" aria-label="${n} sao" ${fbLocked() ? 'disabled' : ''}>★</button>`).join('')}</div>
      <p class="note" id="rate-msg" role="status"></p></section>`);
}

async function rate(id, n) {
  const msg = document.getElementById('rate-msg');
  const stars = drawer.querySelectorAll('[data-rate]');
  stars.forEach(b => { b.disabled = true; });
  const sent = await sendFeedback({ book_id: id, kind: 'rating', rating: n });
  stars.forEach(b => { b.disabled = fbLocked(); b.classList.toggle('on', sent && +b.dataset.rate <= n); });
  if (msg) msg.textContent = sent ? `Đã ghi nhận ${n} sao.` : (state.error || 'Chưa gửi được: đang có luồng chạy, hãy thử lại sau.');
}

function openWeb(i) {
  const x = state.home.streams.s2.payload?.items?.[i];
  if (!x) return;
  const f = x.find, href = safeUrl(f.url);
  showDrawer(`<div class="book-head">${cover(f.title, f.author, 'lg')}<div style="display:grid;gap:10px;align-content:start;min-width:0">
      <h2 id="bk-title">${esc(f.title)}</h2>
      <dl class="meta"><dt>Tác giả</dt><dd>${esc(f.author)}</dd>${f.year ? `<dt>Năm</dt><dd class="num">${esc(f.year)}</dd>` : ''}
        <dt>Nguồn</dt><dd>${href ? `<a href="${esc(href)}" target="_blank" rel="noopener noreferrer">${esc(new URL(href).hostname)}</a>` : 'Không có liên kết hợp lệ'}</dd>
        <dt>Trong kho</dt><dd>Không. Đây là sách tìm thấy trên web.</dd></dl></div></div>
    <section><span class="eyebrow">Trích từ kết quả tìm kiếm</span><blockquote>${esc(f.snippet)}</blockquote></section>
    <section><span class="eyebrow">Vì sao hợp${x.fit ? `: ${esc(FIT_VI[x.fit] || x.fit)}` : ''}</span><p>${esc(x.reason)}</p>${chips(f.matched_facet ? [f.matched_facet] : [])}</section>`);
}

/* ---------- routing ---------- */
function renderTop() {
  const on = state.user !== null;
  document.getElementById('nav').hidden = !on;
  document.getElementById('who').innerHTML = on ? `<span class="num note">#${state.user}</span><button class="btn" data-logout>Đăng xuất</button>` : '';
  document.querySelectorAll('[data-nav]').forEach(a => (a.dataset.nav === state.page ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')));
  document.getElementById('wf-link').href = on ? `workflow/?user=${state.user}` : 'workflow/';
}

async function showLogin() {
  state.gen++; rerunGen++; state.rerun = null; state.nfm = null; resetSearch(); state.page = 'login'; renderTop();
  try { renderLogin(await api('/api/users')); } catch (e) { view.innerHTML = `<p class="note" role="alert">${esc(e.message)}</p>`; }
}

async function login(id) {
  try {
    await api('/api/login', { user_id: id });
    state.user = id; state.page = 'home'; state.error = ''; state.home = null;
    renderTop();
    view.innerHTML = '<p class="note" role="status">Đang tải…</p>';
    loadHome();
  } catch (e) { state.error = e.message; showLogin(); }
}

document.addEventListener('click', e => {
  const t = e.target.closest('[data-login],[data-logout],[data-book],[data-web],[data-close],[data-nav],[data-nfm],[data-reason],[data-rate],[data-rerun]');
  if (!t) return;
  if (t.dataset.nav !== undefined) { e.preventDefault(); go(t.dataset.nav); }
  else if (t.dataset.login !== undefined) login(+t.dataset.login);
  else if (t.dataset.book !== undefined) openBook(t.dataset.book);
  else if (t.dataset.web !== undefined) openWeb(+t.dataset.web);
  else if (t.dataset.nfm !== undefined) { state.nfm = state.nfm === t.dataset.nfm ? null : t.dataset.nfm; renderHome(); }
  else if (t.dataset.reason !== undefined) sendFeedback({ book_id: +t.dataset.bk, kind: 'not_for_me', reason: t.dataset.reason });
  else if (t.dataset.rate !== undefined) rate(+t.dataset.bk, +t.dataset.rate);
  else if (t.dataset.rerun !== undefined) {
    if (t.dataset.rerun === '2') rerun2();
    else if (t.dataset.rerun === 'reset') { rerunGen++; state.rerun = null; renderHome(); }
    else rerun1();
  }
  else if (t.dataset.close !== undefined) closeDrawer();
  else { closeDrawer(); state.user = null; showLogin(); }
});
document.addEventListener('submit', e => {
  if (e.target.id !== 'search-form') return;
  e.preventDefault();
  if (!search.busy) runSearch(new FormData(e.target).get('q'));
});
document.addEventListener('change', e => { if (e.target.dataset.flag) state.flags[e.target.dataset.flag] = e.target.checked; });
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeDrawer(); });
showLogin();

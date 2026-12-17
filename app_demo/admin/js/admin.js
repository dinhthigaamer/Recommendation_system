'use strict';
const $ = id => document.getElementById(id);
const html = v => String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (v, n = 4) => Number(v).toFixed(n).replace('.', ',');
const shortTitle = s => String(s ?? '').replace(/\s*\([^)]*\)\s*$/, '').trim() || String(s ?? '');

const LABELS = ['User-CF', 'Item-CF', 'BiasedMF', 'CBF'];
const STAGE_LABELS = {
  start: 'Khởi đầu (thể loại & độ phổ biến)',
  content: 'Khởi đầu ít lượt (90% CBF + 10% ưu tiên)',
  early: 'WeightedHybrid · Giai đoạn sớm (5–19 lượt)',
  full: 'WeightedHybrid · Đầy đủ (≥ 20 lượt)',
  manual: 'Tùy chỉnh trong yêu cầu',
};
const DEMO_IDS = new Set([2043, 1029, 496, 34590, 12874]);

let profiles = [];
let currentUid = null;
let currentQuery = '';
let autoData = null;
let trialData = null;
let trialRawWeights = null;
let snapshot = null;
let reqSeq = 0;
let mobTab = 'default';
let statusTimer = null;

function toast(msg, ms = 3200) {
  clearTimeout(statusTimer);
  $('admin-status').textContent = msg;
  $('admin-status').hidden = !msg;
  if (ms && msg) statusTimer = setTimeout(() => { $('admin-status').hidden = true; }, ms);
}

async function api(path, body) {
  const resp = await fetch(path, body === undefined ? {} : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (resp.status === 401 || resp.status === 403) {
    location.replace('/admin/login?next=' + encodeURIComponent('/admin/'));
    throw new Error('Cần đăng nhập quản trị.');
  }
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Yêu cầu thất bại.');
  return data;
}

function miniCover(book) {
  const palette = [
    ['#143f3c', '#e1ae59', '#6d9f82'], ['#984428', '#facc91', '#cb744e'],
    ['#263e63', '#e59f74', '#728fb6'], ['#5c3b56', '#f1bb87', '#b17986'],
    ['#834c20', '#eacd86', '#cc894a'], ['#16556a', '#f3d699', '#5c9ca3'],
  ];
  const id = book.book_id, [ink, gold, mid] = palette[id % 6];
  return `<span class="cover" style="background:${ink}"><b>${html(shortTitle(book.title))}</b>
  <svg aria-hidden="true" viewBox="0 0 100 96"><circle cx="69" cy="32" r="17" fill="${gold}"/><path fill="${ink}" d="M0 38L50 73L100 44V95H0"/></svg>
  <i>${html(String(book.authors || '').split(',')[0])}</i></span>`;
}

async function loadProfiles() {
  const [local, samples] = await Promise.all([api('/api/readers'), api('/api/users')]);
  const demo = samples.map(u => ({ id: u.id, name: 'Mẫu #' + u.id, n: u.n, demo: true }));
  const custom = local.readers.map(r => ({ id: r.id, name: r.name + ' (#' + r.id + ')', n: r.n, demo: false }));
  profiles = [...demo, ...custom];
  const sel = $('profile-select');
  const saved = Number(sessionStorage.getItem('admin-profile-v4'));
  const target = profiles.find(p => p.id === currentUid) || profiles.find(p => p.id === saved) || profiles[0];
  sel.innerHTML = profiles.map(p => `<option value="${p.id}">${html(p.name)} · ${p.n} cuốn</option>`).join('');
  if (target) {
    currentUid = target.id;
    sel.value = String(target.id);
    sessionStorage.setItem('admin-profile-v4', String(target.id));
  }
  updateCompareLink();
}

function updateCompareLink() {
  const link = $('compare-link');
  link.href = DEMO_IDS.has(currentUid) ? '/compare.html?user=' + currentUid : '/compare.html';
}

function getSliderValues() {
  return [...$('sliders').querySelectorAll('input[type="range"]')].map(el => Number(el.value));
}

function renderSliders(initialWeights, locked) {
  const vals = initialWeights.map(w => Math.round(w * 100));
  $('sliders').innerHTML = LABELS.map((label, i) => `
    <div class="slider-box">
      <label for="w-${i}"><span>${label}</span><output id="out-${i}"></output></label>
      <input id="w-${i}" type="range" min="0" max="100" step="1" value="${vals[i]}" ${locked ? 'disabled' : ''}>
    </div>
  `).join('');
  updateSliderDisplay(locked);
}

function updateSliderDisplay(locked) {
  const vals = getSliderValues();
  const sum = vals.reduce((a, b) => a + b, 0);
  vals.forEach((v, i) => {
    $('out-' + i).textContent = locked ? 'Khóa' : (sum > 0 ? fmt((v * 100) / sum, 1) + '%' : '0,0%');
  });
  const warn = $('weight-warning');
  if (locked) {
    warn.hidden = true;
    $('btn-apply').disabled = true;
    $('btn-equal').disabled = true;
    $('btn-no-cbf').disabled = true;
    $('btn-reset').disabled = true;
    return;
  }
  $('btn-equal').disabled = false;
  $('btn-no-cbf').disabled = false;
  $('btn-reset').disabled = false;
  if (sum <= 0) {
    warn.textContent = 'Tổng bốn trọng số đang bằng 0. Hãy chọn ít nhất một trọng số dương.';
    warn.hidden = false;
    $('btn-apply').disabled = true;
  } else {
    warn.hidden = true;
    $('btn-apply').disabled = false;
  }
}

function renderMetadata() {
  if (!autoData) return;
  $('profile-meta').innerHTML = [
    `<span class="pill">Mã: <b>#${currentUid}</b></span>`,
    `<span class="pill">Đã chấm: <b>${autoData.n}</b> cuốn</span>`,
    `<span class="pill">Chế độ tự động: <b>${html(STAGE_LABELS[autoData.auto_stage] || autoData.auto_stage)}</b></span>`,
    `<span class="pill">Truy vấn: <b>${currentQuery ? html(currentQuery) : '(không lọc)'}</b></span>`,
    `<span class="pill">Phiên bản phản hồi: <b>v${autoData.version}</b></span>`,
    `<span class="pill">Đã ẩn: <b>${autoData.hidden}</b></span>`,
  ].join('');
  $('admin-filters').innerHTML = autoData.filters.map(f => `<span class="pill">${html(f)}</span>`).join('');
  $('btn-clear-q').hidden = !currentQuery;
  $('auto-weights-text').textContent = autoData.n > 0
    ? 'Tự động: ' + LABELS.map((l, i) => l + ' ' + fmt(autoData.auto_weights[i] * 100, 1) + '%').join(' · ')
    : 'Chưa có lượt chấm: dùng thể loại & độ phổ biến';

  if (autoData.n === 0) {
    $('weight-stage-note').textContent = 'Hồ sơ có 0 lượt chấm nên chỉ dùng thể loại đã chọn và độ phổ biến. Các thanh trượt trọng số được khóa.';
  } else if (autoData.n < 5) {
    $('weight-stage-note').textContent = 'Hồ sơ có 1–4 lượt chấm: chế độ tự động dùng 90% CBF + 10% điểm ưu tiên khởi đầu. Khi thử cấu hình thủ công, trọng số tùy chỉnh sẽ thay hoàn toàn phần ưu tiên khởi đầu đó.';
  } else {
    $('weight-stage-note').textContent = 'Trọng số thử nghiệm được chuẩn hóa về tổng 100% và chỉ áp dụng cho truy vấn so sánh hiện tại.';
  }
}

function renderList(containerId, listData, baselineData) {
  const el = $(containerId);
  if (!listData) {
    el.innerHTML = '<p class="note-line">Chưa chạy cấu hình thử nghiệm. Hãy chỉnh thanh trượt hoặc bấm <b>Bỏ CBF</b> / <b>Chia đều</b> rồi chọn <b>Xếp hạng lại</b>.</p>';
    return;
  }
  if (!listData.items.length) {
    el.innerHTML = '<p class="note-line">Không có sách phù hợp điều kiện lọc.</p>';
    return;
  }
  const basePos = new Map();
  if (baselineData) baselineData.items.forEach((b, idx) => basePos.set(b.book_id, idx));

  el.innerHTML = listData.items.map((b, idx) => {
    let deltaHtml = '';
    if (baselineData) {
      if (!basePos.has(b.book_id)) {
        deltaHtml = '<span class="delta new">Mới vào</span>';
      } else {
        const diff = basePos.get(b.book_id) - idx;
        if (diff > 0) deltaHtml = `<span class="delta up">▲ +${diff}</span>`;
        else if (diff < 0) deltaHtml = `<span class="delta down">▼ ${diff}</span>`;
        else deltaHtml = '<span class="delta">=</span>';
      }
    }
    return `<button type="button" class="book-item" data-col="${baselineData ? 'trial' : 'default'}" data-idx="${idx}">
      <span class="rank-num">#${idx + 1}</span>
      ${miniCover(b)}
      <span class="book-info">
        <h3>${html(shortTitle(b.title))}</h3>
        <p>${html(b.authors)}</p>
        <div class="book-meta">ID #${b.book_id}${b.pages ? ' · ' + b.pages + ' trang' : ''}</div>
      </span>
      <span class="score-col">
        <span class="score-val">${fmt(b.score, 4)}</span>
        ${deltaHtml}
      </span>
    </button>`;
  }).join('');
}

function renderDiffSummary() {
  const box = $('diff-summary');
  if (!autoData || !trialData) {
    box.hidden = true;
    return;
  }
  const defIds = autoData.items.map(x => x.book_id);
  const triIds = trialData.items.map(x => x.book_id);
  const defSet = new Set(defIds);
  const triSet = new Set(triIds);
  const shared = triIds.filter(id => defSet.has(id));
  const entered = triIds.filter(id => !defSet.has(id));
  const left = defIds.filter(id => !triSet.has(id));
  const listCount = Math.max(defIds.length, triIds.length);
  box.hidden = false;
  box.innerHTML = `
    <strong>Đối chiếu danh sách hiện tại (${defIds.length} cuốn mặc định vs ${triIds.length} cuốn thử nghiệm · mốc ${listCount} vị trí):</strong>
    <div class="diff-tags">
      <span class="pill">Số sách chung: <b>${shared.length}/${listCount}</b></span>
      <span class="pill">Sách mới vào (${entered.length}): <b>${entered.length ? entered.map(id => '#' + id).join(', ') : 'Không'}</b></span>
      <span class="pill">Sách rời danh sách (${left.length}): <b>${left.length ? left.map(id => '#' + id).join(', ') : 'Không'}</b></span>
    </div>
  `;
}

function renderColumns() {
  $('default-sub').textContent = autoData
    ? `${autoData.items.length} cuốn · ${LABELS.map((l, i) => l + ' ' + fmt(autoData.weights[i] * 100, 0) + '%').join(' / ')}`
    : '';
  $('trial-sub').textContent = trialData
    ? `${trialData.items.length} cuốn · ${LABELS.map((l, i) => l + ' ' + fmt(trialData.weights[i] * 100, 0) + '%').join(' / ')}`
    : 'Chưa áp dụng cấu hình thử';
  renderList('list-default', autoData, null);
  renderList('list-trial', trialData, autoData);
  renderDiffSummary();
}

async function loadDefault({ preserveTrial = false } = {}) {
  const uid = currentUid;
  const q = currentQuery;
  const seq = ++reqSeq;
  if (!preserveTrial) {
    trialData = null;
    trialRawWeights = null;
  }
  document.body.setAttribute('aria-busy', 'true');
  try {
    const res = await api('/api/admin/live', { user_id: uid, query: q });
    if (seq !== reqSeq || uid !== currentUid || q !== currentQuery) return;
    autoData = res;
    renderMetadata();
    renderSliders(trialRawWeights ? trialData?.weights || res.auto_weights : res.auto_weights, res.n === 0);
    renderColumns();
  } catch (e) {
    if (seq === reqSeq) toast(e.message, 5000);
  } finally {
    if (seq === reqSeq) document.body.removeAttribute('aria-busy');
  }
}

async function runTrial(rawWeights) {
  if (!autoData || autoData.n === 0) return;
  const uid = currentUid;
  const q = currentQuery;
  const seq = ++reqSeq;
  trialRawWeights = [...rawWeights];
  document.body.setAttribute('aria-busy', 'true');
  try {
    const res = await api('/api/admin/live', { user_id: uid, query: q, weights: rawWeights });
    if (seq !== reqSeq || uid !== currentUid || q !== currentQuery) return;
    if (res.version !== autoData.version) {
      // Feedback version changed on the server during comparison: reload both so both share the exact same state.
      const freshAuto = await api('/api/admin/live', { user_id: uid, query: q });
      if (seq !== reqSeq || uid !== currentUid || q !== currentQuery) return;
      autoData = freshAuto;
      renderMetadata();
    }
    trialData = res;
    renderSliders(res.weights, res.n === 0);
    renderColumns();
  } catch (e) {
    if (seq === reqSeq) toast(e.message, 5000);
  } finally {
    if (seq === reqSeq) document.body.removeAttribute('aria-busy');
  }
}

function openAdminDetail(col, idx) {
  const dataset = col === 'trial' ? trialData : autoData;
  const item = dataset?.items?.[idx];
  if (!dataset || !item) return;
  const d = $('admin-detail');

  let breakdownHtml = '';
  if (item.parts && Array.isArray(item.parts)) {
    const rows = LABELS.map((label, i) => {
      const partScore = Number(item.parts[i]);
      const weight = Number(dataset.weights[i]);
      const contrib = partScore * weight;
      const barPct = Math.max(0, Math.min(100, (contrib / 5) * 100));
      return `<tr>
        <td><b>${label}</b></td>
        <td class="num">${fmt(partScore, 4)}</td>
        <td class="num">${fmt(weight * 100, 1)}% (${fmt(weight, 4)})</td>
        <td><div class="bar-track"><span class="bar-fill" style="width:${barPct.toFixed(1)}%"></span></div></td>
        <td class="num"><b>${fmt(contrib, 4)}</b></td>
      </tr>`;
    }).join('');
    const weightedSum = item.parts.reduce((acc, v, i) => acc + Number(v) * Number(dataset.weights[i]), 0);
    const priorNote = item.prior_weight > 0
      ? `<div><b>Hỗn hợp khởi đầu (1–4 lượt):</b> 0,9000 × ${fmt(weightedSum, 4)} + ${fmt(item.prior_weight, 4)} × ${fmt(item.prior_score, 4)} (ưu tiên khởi đầu) = ${fmt(item.raw, 4)}</div>`
      : `<div><b>Tổng tích các thành phần:</b> ${fmt(weightedSum, 4)}</div>`;

    breakdownHtml = `
      <table class="calc-table">
        <thead><tr><th>Nguồn</th><th class="num">Điểm thành phần</th><th class="num">Trọng số</th><th>Tỷ trọng</th><th class="num">Đóng góp</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
      <div class="summary-box">
        ${priorNote}
        <div><b>Điểm trước phạt (raw):</b> ${fmt(item.raw, 4)}</div>
        <div><b>Mức phạt ẩn sách:</b> ${item.penalty > 0 ? '−' + fmt(item.penalty, 4) : '0,0000'}</div>
        <div><b>Điểm sau giới hạn [1, 5]:</b> <strong>${fmt(item.score, 4)}</strong></div>
      </div>
    `;
  } else {
    breakdownHtml = `
      <div class="summary-box">
        <div><b>Trùng thể loại đã chọn:</b> ${item.overlap.length}/${dataset.genres.length}</div>
        <div><b>Độ phổ biến chuẩn hóa:</b> ${fmt(item.popularity, 4)}</div>
        <div><b>Công thức khởi đầu:</b> 1 + 4 × (0,65 × trùng + 0,35 × phổ biến) = ${fmt(item.raw, 4)}</div>
        <div><b>Mức phạt ẩn sách:</b> ${item.penalty > 0 ? '−' + fmt(item.penalty, 4) : '0,0000'}</div>
        <div><b>Điểm sau giới hạn [1, 5]:</b> <strong>${fmt(item.score, 4)}</strong></div>
      </div>
    `;
  }

  d.innerHTML = `
    <button type="button" class="close" aria-label="Đóng">×</button>
    <small>CHI TIẾT TÍNH ĐIỂM (${col === 'trial' ? 'THỬ NGHIỆM' : 'MẶC ĐỊNH'}) · SÁCH #${item.book_id}</small>
    <h2 id="adm-book-title" style="margin:6px 0">${html(item.title)}</h2>
    <p>${html(item.authors)}${item.pages ? ' · ' + item.pages + ' trang' : ''}</p>
    ${breakdownHtml}
    <p class="note-line">Phép tính sử dụng giá trị chưa làm tròn; bảng chỉ làm tròn khi hiển thị. Màn hình thực nghiệm không ghi đánh giá hay ẩn sách.</p>
  `;
  d.querySelector('.close').onclick = () => d.close();
  d.onclick = ev => { if (ev.target === d) d.close(); };
  d.showModal();
}

function captureSnapshot() {
  const activeMode = trialData ? 'trial' : 'auto';
  const activeData = trialData || autoData;
  if (!activeData) return;
  snapshot = {
    user_id: currentUid,
    query: currentQuery,
    mode: activeMode,
    weights: trialRawWeights ? [...trialRawWeights] : null,
    version: activeData.version,
    n: activeData.n,
    items: activeData.items.map(x => x.book_id),
  };
  $('btn-compare-snap').disabled = false;
  $('snap-summary').innerHTML = `Đã chụp mốc hồ sơ <b>#${snapshot.user_id}</b> (<b>${snapshot.n}</b> cuốn, <b>v${snapshot.version}</b>, chế độ <b>${snapshot.mode === 'trial' ? 'Thử nghiệm' : 'Mặc định'}</b>). Bây giờ hãy thao tác trên tab độc giả rồi bấm <b>Tải lại và so sánh</b>.`;
}

async function compareWithSnapshot() {
  if (!snapshot) return;
  const activeMode = trialData ? 'trial' : 'auto';
  if (snapshot.user_id !== currentUid || snapshot.query !== currentQuery || snapshot.mode !== activeMode) {
    $('snap-summary').innerHTML = `<span style="color:#aa4723">Chỉ so sánh hai thời điểm khi cùng hồ sơ (#${snapshot.user_id}), cùng truy vấn và cùng chế độ. Hãy đưa về đúng trạng thái đã chụp rồi thử lại.</span>`;
    return;
  }
  const uid = currentUid;
  const q = currentQuery;
  const seq = ++reqSeq;
  document.body.setAttribute('aria-busy', 'true');
  try {
    const freshAuto = await api('/api/admin/live', { user_id: uid, query: q });
    if (seq !== reqSeq || uid !== currentUid || q !== currentQuery) return;
    autoData = freshAuto;
    let afterData = freshAuto;
    if (snapshot.mode === 'trial' && snapshot.weights) {
      if (freshAuto.n === 0) {
        trialData = null;
        trialRawWeights = null;
      } else {
        trialData = await api('/api/admin/live', { user_id: uid, query: q, weights: snapshot.weights });
        if (seq !== reqSeq || uid !== currentUid || q !== currentQuery) return;
        afterData = trialData;
      }
    }
    await loadProfiles();
    renderMetadata();
    renderSliders(afterData.weights, afterData.n === 0);
    renderColumns();

    const beforeIds = snapshot.items;
    const afterIds = afterData.items.map(x => x.book_id);
    const beforeSet = new Set(beforeIds);
    const afterSet = new Set(afterIds);
    const shared = afterIds.filter(id => beforeSet.has(id));
    const entered = afterIds.filter(id => !beforeSet.has(id));
    const left = beforeIds.filter(id => !afterSet.has(id));
    $('snap-summary').innerHTML = `
      <strong>So sánh trước (v${snapshot.version}, ${snapshot.n} cuốn) → sau (v${afterData.version}, ${afterData.n} cuốn):</strong>
      Giữ lại <b>${shared.length}</b> cuốn · Mới vào: <b>${entered.length ? entered.map(id => '#' + id).join(', ') : 'Không'}</b> · Rời danh sách: <b>${left.length ? left.map(id => '#' + id).join(', ') : 'Không'}</b>.
    `;
  } catch (e) {
    if (seq === reqSeq) toast(e.message, 5000);
  } finally {
    if (seq === reqSeq) document.body.removeAttribute('aria-busy');
  }
}

$('sliders').oninput = () => updateSliderDisplay(autoData?.n === 0);

$('btn-apply').onclick = () => runTrial(getSliderValues());
$('btn-equal').onclick = () => {
  if (!autoData || autoData.n === 0) return;
  [...$('sliders').querySelectorAll('input')].forEach(el => { el.value = '25'; });
  runTrial([25, 25, 25, 25]);
};
$('btn-no-cbf').onclick = () => {
  if (!autoData || autoData.n === 0) return;
  const w = autoData.auto_weights.map((x, i) => (i === 3 ? 0 : Math.round(x * 100)));
  const sum = w.reduce((a, b) => a + b, 0);
  const next = sum > 0 ? w : [1, 1, 1, 0];
  [...$('sliders').querySelectorAll('input')].forEach((el, i) => { el.value = String(next[i]); });
  runTrial(next);
};
$('btn-reset').onclick = () => {
  trialData = null;
  trialRawWeights = null;
  loadDefault();
};

$('profile-select').onchange = e => {
  currentUid = Number(e.target.value);
  sessionStorage.setItem('admin-profile-v4', String(currentUid));
  updateCompareLink();
  loadDefault();
};

$('btn-refresh-profiles').onclick = async () => {
  await loadProfiles();
  await loadDefault({ preserveTrial: Boolean(trialData) });
};

$('admin-search').onsubmit = e => {
  e.preventDefault();
  currentQuery = $('admin-q').value.trim();
  $('admin-q').value = currentQuery;
  loadDefault();
};
$('btn-clear-q').onclick = () => {
  currentQuery = $('admin-q').value = '';
  loadDefault();
};
$('admin-examples').onclick = e => {
  if (!e.target.matches('button')) return;
  currentQuery = $('admin-q').value = e.target.textContent.trim();
  loadDefault();
};

$('list-default').onclick = e => {
  const btn = e.target.closest('[data-idx]');
  if (btn) openAdminDetail('default', Number(btn.dataset.idx));
};
$('list-trial').onclick = e => {
  const btn = e.target.closest('[data-idx]');
  if (btn) openAdminDetail('trial', Number(btn.dataset.idx));
};

$('btn-snap').onclick = captureSnapshot;
$('btn-compare-snap').onclick = compareWithSnapshot;

document.querySelectorAll('[data-mobtab]').forEach(btn => {
  btn.onclick = () => {
    mobTab = btn.dataset.mobtab;
    document.querySelectorAll('[data-mobtab]').forEach(b => b.setAttribute('aria-selected', String(b === btn)));
    $('col-default').classList.toggle('mob-hidden', mobTab !== 'default');
    $('col-trial').classList.toggle('mob-hidden', mobTab !== 'trial');
  };
});

$('btn-logout').onclick = async () => {
  try {
    await fetch('/api/admin/logout', { method: 'POST' });
  } finally {
    location.replace('/admin/login');
  }
};

(async function boot() {
  try {
    await loadProfiles();
    await loadDefault();
  } catch (e) {
    toast(e.message, 5000);
  }
})();

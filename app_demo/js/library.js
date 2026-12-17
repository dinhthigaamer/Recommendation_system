'use strict';
const $ = id => document.getElementById(id);
const html = v => String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const short = s => String(s ?? '').replace(/\s*\([^)]*\)\s*$/, '').trim() || String(s ?? '');
let user, readers, genres, data, books = [], query = '', historyMode = false, timer, busy = false, reqSeq = 0;

async function api(url, body) {
  const resp = await fetch('/api/' + url, body === undefined ? {} : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const value = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(typeof value.detail === 'string' ? value.detail : 'Vui lòng kiểm tra lại thông tin.');
  return value;
}

function message(text, ms = 3400) {
  clearTimeout(timer);
  $('status').textContent = text;
  $('status').hidden = !text;
  if (ms && text) timer = setTimeout(() => { $('status').hidden = true; }, ms);
}

async function perform(fn) {
  if (busy) return;
  busy = true;
  document.body.setAttribute('aria-busy', 'true');
  const delay = setTimeout(() => message('Đang cập nhật…', 0), 500);
  try {
    await fn();
    if ($('status').textContent === 'Đang cập nhật…') message('');
  } catch (e) {
    message(e.message, 6000);
  } finally {
    clearTimeout(delay);
    busy = false;
    document.body.removeAttribute('aria-busy');
  }
}

function cover(book) {
  const palette = [
    ['#143f3c', '#e1ae59', '#6d9f82'], ['#984428', '#facc91', '#cb744e'],
    ['#263e63', '#e59f74', '#728fb6'], ['#5c3b56', '#f1bb87', '#b17986'],
    ['#834c20', '#eacd86', '#cc894a'], ['#16556a', '#f3d699', '#5c9ca3'],
  ];
  const id = book.book_id, [ink, gold, mid] = palette[id % 6];
  const art = [
    `<circle cx="69" cy="32" r="17" fill="${gold}"/><path fill="${mid}" d="M0 58 L21 24 L51 60 L78 36 L100 53V94H0"/><path fill="${ink}" d="M0 38L50 73L100 44V95H0"/>`,
    `<circle cx="50" cy="59" r="41" fill="${mid}"/><circle cx="50" cy="59" r="31" fill="${gold}"/><path fill="${ink}" d="M0 58Q20 46 50 59T100 58V98H0"/>`,
    `<g stroke="${gold}" fill="none" stroke-width="1.5">${[0, 6, 12, 18, 24, 30, 36, 42].map(x => `<path d="M${x} 76Q${x + 6} 24 ${x + 45} 21T${x + 99} 4"/>`).join('')}</g><circle fill="${mid}" cx="24" cy="32" r="12"/>`,
    `<path d="M15 70V42A35 35 0 0 1 85 42V70Z" fill="${mid}"/><path d="M26 70V45A24 24 0 0 1 74 45V70Z" fill="${ink}"/><circle cx="50" cy="46" r="13" fill="${gold}"/>`,
  ];
  return `<span class="cover" style="background:${ink}"><b>${html(short(book.title))}</b>
  <svg aria-hidden="true" viewBox="0 0 100 96">${art[Math.floor(id / 3) % 4]}</svg><i>${html(String(book.authors || '').split(',')[0])}</i></span>`;
}

function profileList(list) {
  return `<div class="local">${list.map(r => `<button type="button" data-uid="${r.id}">${html(r.name)}<span>${r.n} sách đã chấm →</span></button>`).join('')}</div>`;
}

async function init() {
  const seq = ++reqSeq;
  const [local, samples] = await Promise.all([api('readers'), api('users')]);
  if (seq !== reqSeq) return;
  genres = local.genres;
  const demo = samples.map(r => ({ ...r, demo: true, name: 'Độc giả #' + r.id }));
  readers = [...local.readers, ...demo];
  const last = readers.find(r => r.id === Number(localStorage.getItem('reader-v3')));
  if (last) {
    await enter(last);
    return;
  }
  $('welcome').hidden = false;
  $('reader').hidden = $('switch').hidden = $('nav').hidden = $('create').hidden = true;
  $('choices').hidden = false;
  $('choices').innerHTML = `<h2>Chọn hồ sơ đọc</h2>${local.readers.length ? profileList(local.readers) : ''}
  <p>Đọc thử với lịch sử có sẵn</p>${profileList(demo)}
  <button type="button" class="primary" id="new">＋ Tạo hồ sơ mới</button><p>Hồ sơ được lưu trên máy chạy ứng dụng. Bất kỳ ai dùng máy đều có thể chọn hồ sơ.</p>`;
  $('new').onclick = onboard;
  document.querySelector('.shelf').innerHTML = [
    ['Jane Eyre', 'Charlotte Brontë', 6],
    ['The Hobbit', 'J.R.R. Tolkien', 1],
    ['Dune', 'Frank Herbert', 11],
  ].map(([title, authors, book_id]) => cover({ title, authors, book_id })).join('');
}

function onboard() {
  $('choices').hidden = true;
  $('create').hidden = false;
  $('genres').innerHTML = Object.entries(genres)
    .map(([g, v]) => `<button type="button" aria-pressed="false" data-genre="${html(g)}">${html(v)}</button>`)
    .join('');
  $('name').focus();
  updateCount();
}

const chosen = () => [...$('genres').querySelectorAll('[aria-pressed=true]')].map(el => el.dataset.genre);

function updateCount() {
  const n = chosen().length;
  $('count').textContent = n + '/5';
  $('create').querySelector('[type=submit]').disabled = n < 3;
  for (const el of $('genres').children) el.disabled = n >= 5 && el.ariaPressed !== 'true';
}

$('genres').onclick = e => {
  if (!e.target.dataset.genre) return;
  e.target.ariaPressed = String(e.target.ariaPressed !== 'true');
  updateCount();
};

$('back').onclick = () => {
  $('choices').hidden = false;
  $('create').hidden = true;
};

$('choices').onclick = e => {
  const button = e.target.closest('[data-uid]');
  if (!button) return;
  const target = readers.find(r => r.id === Number(button.dataset.uid));
  if (target) perform(() => enter(target));
};

$('create').onsubmit = e => {
  e.preventDefault();
  perform(async () => enter(await api('readers', { name: $('name').value, genres: chosen() })));
};

async function enter(profile) {
  user = profile;
  query = $('q').value = '';
  historyMode = false;
  await load();
  if (!user || user.id !== profile.id) return;
  localStorage.setItem('reader-v3', user.id);
  $('welcome').hidden = true;
  $('reader').hidden = $('nav').hidden = $('switch').hidden = false;
  $('switch').textContent = user.name + '  ⇄';
  $('switch').title = 'Đổi hồ sơ';
}

$('switch').onclick = () => perform(async () => {
  reqSeq++;
  user = null;
  data = null;
  books = [];
  localStorage.removeItem('reader-v3');
  $('name').value = '';
  await init();
});

function nav(isHistory) {
  historyMode = isHistory;
  $('home').classList.toggle('active', !isHistory);
  $('history').classList.toggle('active', isHistory);
  $('discover').hidden = isHistory;
  $('clear').hidden = isHistory || !query;
}

function introCopy(res) {
  if (res.n === 0) {
    const names = res.genres.map(g => (genres[g] || g).toLowerCase()).join(', ');
    return 'Gợi ý ban đầu dựa trên thể loại bạn chọn: ' + names + '. Chấm thêm vài cuốn từng đọc để chúng mình hiểu gu của bạn hơn.';
  }
  if (res.n < 5) {
    return 'Gợi ý đang làm quen với những cuốn bạn vừa đánh giá. Chấm thêm vài cuốn từng đọc để chúng mình hiểu gu của bạn hơn.';
  }
  return 'Gợi ý được chọn từ những cuốn bạn đã đánh giá. Mở từng cuốn để xem lý do, chấm sao hoặc ẩn nếu không hợp gu.';
}

async function load() {
  if (!user) return;
  const uid = user.id;
  const q = query;
  const seq = ++reqSeq;
  const next = await api('live', { user_id: uid, query: q });
  if (seq !== reqSeq || !user || user.id !== uid) return;
  data = next;
  nav(false);
  $('greeting').textContent = user.demo ? 'Kệ sách của bạn' : 'Chào ' + user.name + '!';
  $('eyebrow').textContent = data.n ? 'DÀNH CHO BẠN' : 'TỪ NHỮNG THỂ LOẠI BẠN CHỌN';
  $('reason').textContent = introCopy(data);
  $('title').textContent = q
    ? 'Kết quả phù hợp (' + data.items.length + ')'
    : (data.n ? 'Dành cho bạn' : 'Từ những thể loại bạn chọn');
  $('filters').innerHTML = data.filters.map(g => `<span>${html(g)}</span>`).join('');
  render(data.items);
}

function search(q) {
  perform(async () => {
    query = $('q').value = q.trim();
    await load();
  });
}

$('home').onclick = $('clear').onclick = () => search('');
$('search').onsubmit = e => {
  e.preventDefault();
  search($('q').value);
};
$('examples').onclick = e => {
  if (e.target.matches('button')) search(e.target.textContent);
};

async function showHistory() {
  if (!user) return;
  const uid = user.id;
  const seq = ++reqSeq;
  const list = await api('readers/' + uid + '/history');
  if (seq !== reqSeq || !user || user.id !== uid) return;
  nav(true);
  $('title').textContent = 'Sách đã đánh giá (' + list.length + ')';
  $('filters').textContent = '';
  render(list);
}

$('history').onclick = () => perform(showHistory);

function primaryGenre(book) {
  const g = (book.genres || [])[0];
  return g ? (genres[g] || g) : 'Gợi ý đọc';
}

function render(items) {
  books = items;
  $('grid').innerHTML = items.map((b, i) => `<button type="button" class="card" data-i="${i}">
    <span class="mat"><span class="pin">${String(i + 1).padStart(2, '0')}</span>${cover(b)}</span>
    <h3>${html(short(b.title))}</h3><p>${html(String(b.authors || '').split(',')[0])}</p>
    <span class="meta">${historyMode ? '★ ' + b.rating + '/5' : html(primaryGenre(b))}<span>${historyMode ? 'Sửa sao →' : 'Chi tiết →'}</span></span></button>`).join('') ||
    `<p style="grid-column:1/-1">${historyMode
      ? 'Bạn chưa đánh giá sách nào. Mở mục Dành cho bạn để bắt đầu.'
      : 'Không tìm thấy sách phù hợp trong số sách chưa chấm. Thử bớt điều kiện hoặc xóa bộ lọc.'}</p>`;
}

function explain(b) {
  if (historyMode) {
    return `<div class="details"><b>Đánh giá của bạn</b><p>Bạn đã chấm ${b.rating} sao. Chọn lại số sao bên dưới để cập nhật.</p></div>`;
  }
  const blocks = [];
  if (b.filter_note) {
    blocks.push(`<div class="filter-note"><b>Khớp điều kiện tìm kiếm</b><p>${html(b.filter_note)}</p></div>`);
  }
  if (b.reason) {
    blocks.push(`<div class="details"><b>Vì sao gợi ý cuốn này?</b><p>${html(b.reason)}</p></div>`);
  }
  return blocks.join('');
}

$('grid').onclick = e => {
  const button = e.target.closest('.card');
  if (!button) return;
  const b = books[button.dataset.i], d = $('detail');
  if (!b) return;
  d.innerHTML = `<button type="button" class="close" aria-label="Đóng">×</button>
  <small>SÁCH #${b.book_id}${b.pages ? ' · ' + b.pages + ' TRANG' : ''}</small>
  <h2 id="booktitle">${html(b.title)}</h2><p>${html(b.authors)}</p>
  <div class="chips">${(b.genres || []).slice(0, 5).map(g => `<span>${html(genres[g] || g)}</span>`).join('')}</div>
  ${b.description ? `<p>${html(b.description)}${b.description.length === 300 ? '…' : ''}</p>` : ''}
  ${explain(b)}<b>Đánh giá của bạn</b>
  <div class="row"><div id="stars">${[1, 2, 3, 4, 5].map(r => `<button type="button" data-v="${r}" aria-label="${r} sao" title="${r} sao">${!b.rating || r <= b.rating ? '★' : '☆'}</button>`).join('')}</div>
  ${historyMode ? '' : '<button type="button" id="hide">Không hợp gu</button>'}</div>`;
  d.querySelector('.close').onclick = () => d.close();
  d.onclick = event => {
    if (event.target === d) {
      d.close();
      return;
    }
    const el = event.target.closest('[data-v], #hide');
    if (!el) return;
    const rating = Number(el.dataset.v);
    if (!rating && el.id !== 'hide') return;
    d.close();
    perform(async () => {
      await api('feedback', {
        user_id: user.id,
        book_id: b.book_id,
        ...(rating ? { kind: 'rating', rating } : { kind: 'not_for_me', reason: 'off_taste' }),
      });
      const wasHistory = historyMode;
      await load();
      if (wasHistory) await showHistory();
      message(rating ? 'Đã lưu ' + rating + ' sao và cập nhật gợi ý cho bạn.' : 'Đã ẩn cuốn sách này khỏi gợi ý.');
    });
  };
  d.showModal();
};

perform(init);

const byId = id => document.getElementById(id);
const pageNames = ['home', 'scene', 'compare'];
const statuses = {
  ready: '待开始', queued: '排队中', running: '重建中', completed: '已完成',
  failed: '重建失败', interrupted: '已中断', cancelled: '已取消',
};
const stageNames = {
  extracting: '视频选帧', features: '提取图像特征', matching: '匹配图像特征',
  mapping: '估计相机', training: '训练高斯模型', exporting: '导出模型',
};
const stages = [
  ['视频选帧', ['extracting']], ['相机估计', ['features', 'matching', 'mapping']],
  ['高斯训练', ['training']], ['模型导出', ['exporting']],
];
let routeVersion = 0;
let pollTimer;
let activeJob;
let startingJob = false;
let uploadInProgress = false;
let banana;
let viewer;
let modelKey;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function notice(message = '') {
  byId('notice').textContent = message;
  byId('notice').hidden = !message;
}

async function api(path, options) {
  const response = await fetch(path, {cache: 'no-store', ...options});
  const type = response.headers.get('Content-Type') || '';
  if (!type.includes('application/json')) {
    throw Error(`本地服务在 ${path.split('?')[0]} 返回了 ${type.split(';')[0] || '未知格式'}（HTTP ${response.status}）。请在 OrbitSplat 工作台地址重新打开。`);
  }
  const data = await response.json();
  if (!response.ok) throw Error(data.error || data.reason || `请求失败（HTTP ${response.status}）`);
  return data;
}

function duration(value) {
  if (!Number.isFinite(Number(value)) || value == null) return '';
  if (value < 60) return `${Number(value).toFixed(1)} 秒`;
  return `${Math.floor(value / 60)} 分 ${Math.floor(value % 60)} 秒`;
}

function videoInfo(job) {
  return [duration(job.duration), job.width && job.height ? `${job.width} × ${job.height}` : null]
    .filter(Boolean).join(' · ');
}

function showPage(page) {
  for (const name of pageNames) byId(name).hidden = name !== page;
}

function showRecent(jobs) {
  const grid = byId('recentScenes');
  grid.replaceChildren();
  byId('recentCount').textContent = jobs.length ? `${jobs.length} 个场景` : '';
  if (!jobs.length) {
    grid.append(element('p', 'recent-empty', '暂无场景。导入的视频和重建结果会保存在这里。'));
    return;
  }
  for (const job of jobs) {
    const card = element('a', 'recent-card');
    card.href = '#scene/' + job.id;
    const cover = element('div', 'recent-cover');
    if (job.thumbnail_url) {
      const image = element('img');
      image.src = job.thumbnail_url;
      image.alt = '';
      image.loading = 'lazy';
      cover.append(image);
    }
    const info = element('div', 'recent-info');
    info.append(element('strong', '', job.name));
    const date = job.created_at ? new Date(job.created_at * 1000).toLocaleString('zh-CN', {
      month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false,
    }) : '';
    info.append(element('small', '', [statuses[job.status] || job.status, date].filter(Boolean).join(' · ')));
    const arrow = element('span', 'card-arrow', '↗');
    arrow.ariaHidden = 'true';
    card.append(cover, info, arrow);
    grid.append(card);
  }
}

function resetUploadPrompt() {
  byId('dropTitle').textContent = '拖入视频';
  byId('dropHint').textContent = '支持 iPhone MOV 和 MP4';
  byId('chooseVideo').disabled = false;
  byId('newScene').disabled = false;
  byId('dropZone').classList.remove('busy');
}

async function importFile(file) {
  if (!file || uploadInProgress) return;
  if (!/\.(mov|mp4)$/i.test(file.name)) {
    notice('请选择 MOV 或 MP4 视频。');
    return;
  }
  location.hash = '/';
  uploadInProgress = true;
  notice();
  byId('dropZone').classList.add('busy');
  byId('chooseVideo').disabled = true;
  byId('newScene').disabled = true;
  byId('dropTitle').textContent = file.name;
  byId('dropHint').textContent = '正在导入本机素材并读取视频信息…';
  try {
    const job = await api('/api/jobs?name=' + encodeURIComponent(file.name), {method: 'POST', body: file});
    if (['', '#', '#/'].includes(location.hash)) location.hash = 'scene/' + job.id;
  } catch (error) {
    notice('导入失败。' + error.message);
  } finally {
    uploadInProgress = false;
    resetUploadPrompt();
    byId('videoInput').value = '';
  }
}

function buildDetails(job) {
  const metrics = job.metrics || {};
  const fields = [
    ['任务 ID', job.id], ['源视频', job.name], ['视频信息', videoInfo(job)],
    ['训练器', [metrics.trainer, metrics.backend].filter(Boolean).join(' · ')],
    ['视频总帧数', metrics.input_frames], ['选取帧数', metrics.selected_frames], ['注册相机', metrics.registered_cameras],
    ['训练步数', metrics.training_steps], ['最终高斯数', metrics.gaussians],
    ['重建耗时', duration(metrics.elapsed_seconds)],
  ];
  const dl = byId('sceneDetails');
  dl.replaceChildren();
  for (const [name, value] of fields) {
    if (value == null || value === '') continue;
    const pair = element('div');
    pair.append(element('dt', '', name), element('dd', '', typeof value === 'number' ? value.toLocaleString('zh-CN') : value));
    dl.append(pair);
  }
  byId('details').hidden = false;
}

function renderProgress(job) {
  const stageIndex = stages.findIndex(([, keys]) => keys.includes(job.stage));
  const nodes = stages.map(([title], index) => element('span',
    stageIndex === index ? 'current' : index < stageIndex ? 'done' : '', title));
  byId('stages').replaceChildren(...nodes);
  const progress = byId('progressBar');
  const measurable = job.completed_units != null && job.total_units > 0;
  let label = '';
  if (measurable) {
    progress.max = Number(job.total_units);
    progress.value = Number(job.completed_units);
    label = `${job.completed_units} / ${job.total_units} ${job.unit || ''}`.trim();
  } else if (Number.isFinite(job.progress)) {
    progress.max = 100;
    progress.value = job.progress;
    label = `${Math.round(job.progress)}%`;
  } else {
    progress.removeAttribute('value');
  }
  byId('progressLabel').textContent = stageNames[job.stage] || statuses[job.status] || '正在处理';
  byId('progressValue').textContent = label;
}

async function discardViewer() {
  const old = viewer;
  viewer = null;
  modelKey = null;
  byId('viewerHost').replaceChildren();
  byId('resetView').disabled = true;
  if (old) {
    try { await old.dispose(); } catch (error) { console.warn('Viewer cleanup', error); }
  }
}

async function showViewer(key, url, camera, degree, version) {
  if (key === modelKey) return;
  modelKey = key;
  byId('viewerPanel').hidden = false;
  byId('prepCard').hidden = true;
  byId('viewerMessage').textContent = '正在加载高斯模型…';
  byId('viewerMessage').hidden = false;
  byId('resetView').disabled = true;
  try {
    if (!url || !camera) throw Error('该场景缺少模型或相机文件。');
    const {OrbitViewer} = await import('/static/orbit-viewer.js');
    if (version !== routeVersion) return;
    const mount = element('div', 'viewer-mount');
    byId('viewerHost').replaceChildren(mount);
    viewer = new OrbitViewer(mount);
    await viewer.load(url, camera, degree == null ? {} : {degree});
    if (version !== routeVersion) return;
    byId('viewerMessage').hidden = true;
    byId('resetView').disabled = false;
  } catch (error) {
    if (version !== routeVersion) return;
    byId('viewerMessage').textContent = '模型加载失败。' + error.message;
  }
}

async function renderJob(job, version) {
  activeJob = job;
  byId('sceneBack').href = '#/';
  byId('sceneBack').textContent = '← 返回工作台';
  byId('sceneTitle').textContent = job.name;
  const sourceInfo = videoInfo(job);
  byId('sceneSubtitle').textContent = [statuses[job.status] || job.status, sourceInfo && '源视频 ' + sourceInfo].filter(Boolean).join(' · ');
  byId('newScene').hidden = false;
  buildDetails(job);
  if (job.status === 'completed') {
    await showViewer(job.id, job.model_url, job.camera_url, job.metrics?.sh_degree, version);
    return;
  }
  const ready = job.status === 'ready';
  const busy = ['running', 'queued'].includes(job.status);
  byId('prepCard').hidden = false;
  byId('viewerPanel').hidden = true;
  const image = byId('sourceImage');
  image.hidden = !job.thumbnail_url;
  if (job.thumbnail_url && image.getAttribute('src') !== job.thumbnail_url) image.src = job.thumbnail_url;
  byId('startReconstruction').hidden = !ready;
  byId('startReconstruction').disabled = startingJob;
  byId('progressPanel').hidden = !busy;
  byId('taskStatus').textContent = busy ? '重建进度' : '视频素材';
  const stageTitle = busy && stageNames[job.stage];
  byId('taskTitle').textContent = ready ? '视频已就绪' : stageTitle || statuses[job.status] || job.status;
  byId('taskMessage').textContent = ready ? '开始后将自动选帧、估计相机位置，并训练高斯模型。' : job.message || '';
  if (busy) {
    renderProgress(job);
    pollTimer = setTimeout(() => loadScene(job.id, version), 1050);
  }
}

async function loadScene(id, version) {
  try {
    const job = await api('/api/jobs/' + encodeURIComponent(id));
    if (version !== routeVersion) return;
    notice();
    await renderJob(job, version);
  } catch (error) {
    if (version !== routeVersion) return;
    notice(error.message);
    if (activeJob && ['running', 'queued'].includes(activeJob.status)) {
      pollTimer = setTimeout(() => loadScene(id, version), 2500);
    }
  }
}

async function startJob() {
  if (!activeJob || activeJob.status !== 'ready' || startingJob) return;
  const version = routeVersion;
  startingJob = true;
  byId('startReconstruction').disabled = true;
  try {
    const job = await api('/api/jobs/' + activeJob.id + '/start', {method: 'POST'});
    if (version === routeVersion) {
      notice();
      await renderJob(job, version);
    }
  } catch (error) {
    if (version === routeVersion) notice('无法开始重建。' + error.message);
  } finally {
    startingJob = false;
    byId('startReconstruction').disabled = false;
  }
}

const roleNames = {truth: '真实照片', A: '均匀采样', B: '置信度加权'};

function openPhoto(url, caption) {
  byId('lightboxImage').src = url;
  byId('lightboxImage').alt = caption;
  byId('lightboxCaption').textContent = caption;
  byId('lightbox').showModal();
}

function renderComparison(frame) {
  byId('compareTitle').textContent = frame;
  const route = frame.endsWith('15') ? '#compare/15' : '#compare/08';
  document.querySelectorAll('[data-frame]').forEach(link => {
    link.setAttribute('aria-current', link.dataset.frame === frame ? 'true' : 'false');
  });
  const grid = byId('imageGrid');
  grid.replaceChildren();
  for (const arm of ['truth', 'A', 'B']) {
    const score = banana.metrics[frame]?.[arm];
    const url = banana.frames[frame][arm];
    const card = element('article', 'image-card');
    const head = element('div', 'image-head');
    if (arm !== 'truth') head.append(element('span', 'arm', arm));
    head.append(element('h3', '', roleNames[arm]));
    const photo = element('button', 'photo');
    photo.type = 'button';
    const image = element('img');
    image.src = url;
    image.alt = frame + ' · ' + roleNames[arm];
    photo.setAttribute('aria-label', '放大 ' + image.alt);
    photo.append(image);
    photo.onclick = () => openPhoto(url, image.alt);
    card.append(head, photo);
    const info = element('div', 'score');
    if (score) {
      const scores = element('div', 'score-values');
      scores.append(element('strong', '', score.psnr.toFixed(4) + ' dB'), element('small', '', 'PSNR · SSIM ' + score.ssim.toFixed(4)));
      const link = element('a', 'model-link', '打开模型 ↗');
      link.href = route + '/' + arm;
      link.setAttribute('aria-label', '打开模型 ' + arm);
      info.append(scores, link);
    } else {
      info.append(element('strong', 'truth-label', '参考图像'), element('small', '', '同机位实拍'));
    }
    card.append(info);
    grid.append(card);
  }
  const summary = banana.summary;
  byId('experimentSummary').hidden = !summary;
  if (summary) {
    const count = Array.isArray(summary.seeds) ? summary.seeds.length : summary.seeds;
    const views = Object.keys(banana.frames).length;
    byId('protocolSettings').textContent = `逐图展示种子 ${banana.seed} · 每组 ${summary.points} 个初始点 · ${summary.steps} 步训练。汇总覆盖 ${count} 个种子、${views} 个测试视角。`;
    byId('psnrDelta').textContent = signed(summary.psnr_delta, 4) + ' dB';
    byId('ssimDelta').textContent = signed(summary.ssim_delta, 6);
  }
}

function signed(value, precision) {
  return (value >= 0 ? '+' : '') + Number(value).toFixed(precision);
}

async function navigate() {
  const version = ++routeVersion;
  clearTimeout(pollTimer);
  activeJob = null;
  void discardViewer();
  notice();
  const [page, slot, arm] = location.hash.replace(/^#\/?/, '').split('/');
  const comparing = page === 'compare';
  byId('navStudio').setAttribute('aria-current', comparing ? 'false' : 'page');
  byId('navCompare').setAttribute('aria-current', comparing ? 'page' : 'false');
  byId('prepCard').hidden = true;
  byId('viewerPanel').hidden = true;
  byId('details').hidden = true;
  byId('details').open = false;
  byId('sceneTitle').textContent = '正在打开场景…';
  byId('sceneSubtitle').textContent = '';
  window.scrollTo(0, 0);
  try {
    if (comparing) {
      const frame = slot === '15' ? 'frame_00015' : 'frame_00008';
      const openModel = arm === 'A' || arm === 'B';
      showPage(openModel ? 'scene' : 'compare');
      const result = banana || await api('/api/banana');
      if (version !== routeVersion) return;
      banana = result;
      if (!openModel) {
        renderComparison(frame);
      } else {
        byId('newScene').hidden = true;
        byId('sceneBack').href = slot === '15' ? '#compare/15' : '#compare';
        byId('sceneBack').textContent = '← 返回初始化对比';
        byId('sceneTitle').textContent = 'Banana · ' + arm + ' ' + roleNames[arm];
        byId('sceneSubtitle').textContent = `VGGT + OpenSplat · 种子 ${banana.seed} · ${frame}`;
        await showViewer(frame + arm, banana.models[arm], banana.cameras[frame], 0, version);
      }
    } else if (page === 'scene' && slot) {
      showPage('scene');
      byId('sceneBack').href = '#/';
      byId('sceneBack').textContent = '← 返回工作台';
      await loadScene(slot, version);
    } else {
      showPage('home');
      const jobs = await api('/api/jobs');
      if (version === routeVersion) showRecent(jobs);
    }
  } catch (error) {
    if (version === routeVersion) notice(error.message);
  }
}

byId('chooseVideo').onclick = byId('newScene').onclick = () => byId('videoInput').click();
byId('dropZone').onclick = event => {
  if (!uploadInProgress && !event.target.closest('button')) byId('videoInput').click();
};
byId('videoInput').onchange = event => importFile(event.target.files[0]);
byId('startReconstruction').onclick = startJob;
byId('resetView').onclick = () => viewer?.reset();
byId('lightbox').onclick = event => {
  if (event.target === byId('lightbox')) byId('lightbox').close();
};
window.addEventListener('dragover', event => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = 'copy';
  byId('dropZone').classList.add('dragging');
});
window.addEventListener('dragleave', event => {
  if (!event.relatedTarget) byId('dropZone').classList.remove('dragging');
});
window.addEventListener('drop', event => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  byId('dropZone').classList.remove('dragging');
  if (event.dataTransfer.files.length !== 1) {
    notice('请每次导入一个视频，每个视频会保存为独立场景。');
    return;
  }
  void importFile(event.dataTransfer.files[0]);
});
window.addEventListener('hashchange', navigate);
void navigate();

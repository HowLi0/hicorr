/* hicorr — front end.
 *
 * The layout, the palette and the metrics are the prototype's; this file only
 * supplies behaviour. The rule the previous front end was held to still holds:
 * nothing here computes a displacement, a strain or a colour. Numbers come from
 * the Rust side, which is where the correlator lives, and a panel that has no
 * numbers says so instead of inventing plausible ones.
 *
 * Runs both inside Tauri and in a plain browser. Without the Tauri bridge the
 * shell still renders, which is what makes the design reviewable without
 * building the binary.
 */

'use strict';

/* ============================ the bridge ============================ */

const TAURI = window.__TAURI__ ?? null;
const invoke = TAURI ? TAURI.core.invoke : async () => {
  throw new Error('未在 Tauri 中运行：这个页面只能显示界面，不能读取文件或运行计算。');
};
const pickDirectory = TAURI ? TAURI.dialog.open : async () => null;

/* ============================ small helpers ============================ */

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

function el(tag, cls, html) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (html != null) node.innerHTML = html;
  return node;
}

function esc(text) {
  return String(text).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
}

/** Group digits, keeping the sign and the fractional part untouched. */
function fmtInt(n) {
  return Number(n).toLocaleString('en-US');
}

/** A number with a fixed number of decimals, or an em dash when it is not one. */
function fmtNum(v, digits = 2) {
  return Number.isFinite(v) ? v.toFixed(digits) : '—';
}

let toastTimer = 0;
function toast(message, kind) {
  const box = $('#toast');
  box.textContent = message;
  box.className = 'on' + (kind ? ' ' + kind : '');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.className = ''; }, kind === 'err' ? 6000 : 3200);
}

/* ============================ the log ============================ */

/* A ring, not an array that grows: a sequence run logs one line per frame, and
 * 500 frames x several runs is enough to make the DOM the slowest part of the
 * application. 2000 lines is more than a person scrolls back through. */
const LOG_LIMIT = 2000;
const logLines = [];

function stamp() {
  const d = new Date();
  const p = (n, w = 2) => String(n).padStart(w, '0');
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}.${p(d.getMilliseconds(), 3)}`;
}

function log(level, target, message) {
  const line = { t: stamp(), level, target, message };
  logLines.push(line);
  if (logLines.length > LOG_LIMIT) logLines.splice(0, logLines.length - LOG_LIMIT);

  const body = $('#logbody');
  const atBottom = body.scrollHeight - body.scrollTop - body.clientHeight < 24;
  body.appendChild(logLineNode(line));
  while (body.childElementCount > LOG_LIMIT) body.firstElementChild.remove();
  // Only follow the tail when the reader is already at it; otherwise scrolling
  // back to read an error would be undone by the next frame's log line.
  if (atBottom) body.scrollTop = body.scrollHeight;
}

function logLineNode(line) {
  const row = el('div');
  const cls = { info: 'I', warn: 'W', error: 'E', debug: 'D' }[line.level] ?? 'I';
  const tag = { info: 'INFO ', warn: 'WARN ', error: 'ERROR', debug: 'DEBUG' }[line.level] ?? 'INFO ';
  row.innerHTML =
    `<span class="t">${line.t}</span> <span class="${cls}">${tag}</span> ` +
    `<span class="D">${esc(line.target).padEnd(16, ' ')}</span> ${esc(line.message)}`;
  return row;
}

/* ============================ menus ============================ */

const M = (l, dlg, k, act) => ({ l, dlg, k, act });
const SEP = { sep: 1 };
const GRP = (g) => ({ g });

const MENUS = [
  { l: '文件(F)', i: [
    // No accelerator is advertised that the WebView's own table owns: Ctrl+P
    // already turned out to open its print sheet before the page sees the key,
    // and a menu that promises a shortcut is a contract.
    M('新建项目…', null, null, 'project-new'),
    M('打开项目…', null, 'Ctrl+O', 'project-open'),
    M('保存项目', null, null, 'project-save'),
    M('项目另存为…', null, null, 'project-save-as'),
    M('关闭项目', null, null, 'project-close'), SEP,
    GRP('导入'),
    M('导入图像序列…', 'D-004', 'Ctrl+I', 'open-sequence'),
    M('导入图像对…', null, null, 'open-stereo'),
    M('导入体数据 (Volume)…', 'D-005'),
    M('导入标定文件…'), M('导入 POI 文件 (CSV)…'), SEP,
    GRP('导出'),
    M('导出结果表 (CSV)…', 'D-020', 'Ctrl+E'),
    M('导出云图 (PNG/TIFF)…', 'D-021'),
    M('导出点云 (PLY)…', 'D-022'),
    M('导出报告 (HTML/PDF)…', 'D-023'),
    M('批量导出…', 'D-024'), SEP,
    M('退出', null, 'Alt+F4', 'quit'),
  ] },
  { l: '相机(C)', i: [
    M('相机管理器…', 'D-030'), M('相机属性…', 'D-031'), M('触发与同步…', 'D-032'),
    M('采集设置…', 'D-033'), SEP,
    M('开始采集', null, 'F5'), M('停止采集', null, 'F6'),
    M('单帧采集', null, 'F7'), M('实时预览', null, 'F8'), SEP,
    M('采集为参考帧'), M('清空帧缓冲', 'CONFIRM'),
  ] },
  { l: '标定(B)', i: [
    M('标定板设置…', 'D-040'), M('采集标定图像…', 'D-041'), M('检测标定特征…', 'D-042'),
    M('选择标定图像…', null, null, 'calib-images'),
    M('求解标定…', null, null, 'calibrate'), M('标定报告…', null, null, 'stereo-report'),
    M('极线检查…', 'D-045'), SEP,
    M('手动编辑内参…', 'D-046'), M('加载标定文件…'), M('保存标定文件…'),
  ] },
  { l: '计算(D)', i: [
    M('计算设置…', 'D-050', 'F9'), SEP,
    M('矩形 ROI', null, 'R', 'roi-rect'), M('椭圆 ROI', null, 'E', 'roi-ellipse'),
    M('多边形 ROI', null, 'P', 'roi-polygon'), M('套索 ROI', null, 'L', 'roi-lasso'),
    M('裁剪 ROI', null, 'C', 'roi-crop'), M('反选 ROI', null, 'I', 'roi-invert'),
    M('清除 ROI', null, null, 'roi-clear'), SEP,
    M('POI 网格…', 'D-052'),
    M('参考帧设置…', 'D-053'), M('时序种子与金字塔…', 'D-054'), M('实时引擎策略…', 'D-055'), SEP,
    M('3D 序列重建', null, null, 'stereo-run'),
    M('立体匹配设置…', 'D-056'), M('应变计算设置…', 'D-057'), SEP,
    M('运行计算', null, 'F9', 'run'), M('暂停 / 继续', null, 'F10'),
    M('取消计算', 'CONFIRM', 'Shift+F10'), SEP,
    M('批量序列计算…', 'D-059'), M('计算报告…', 'D-060'),
  ] },
  { l: '可视化(V)', i: [
    M('3D 视图设置…', 'D-061'), M('云图设置…', 'D-062'), M('矢量图设置…', 'D-063'),
    M('剖面 / 切片…', 'D-064'), M('时间曲线…', 'D-065'), SEP,
    M('图像显示设置…', 'D-066'), M('图层…', 'D-067'), M('布局…', 'D-068'), SEP,
    M('重置视图', null, 'Home', 'reset-view'),
  ] },
  { l: '工具(T)', i: [
    M('设备与 GPU…', 'D-070'), M('性能与线程…', 'D-071'), M('参数预设…', 'D-072'),
    M('日志设置…', 'D-073'), M('脚本 / 批处理…', 'D-074'), SEP,
    M('首选项…', 'D-075', 'Ctrl+,'),
  ] },
  { l: '帮助(H)', i: [
    M('快捷键一览…', 'D-080', 'F1'), M('用户手册'),
    M('关于 hicorr…', null, null, 'about'), M('诊断自检…', 'D-076'),
  ] },
];

/* Icon paths are the prototype's: a 24x24 stroke set drawn with `currentColor`,
 * so a toolbar button's icon follows the button's own state without a second
 * rule for each. */
const ICONS = {
  open: '<path d="M3 6h5l2 2h8v9H3z"/>',
  acq: '<circle cx="12" cy="12" r="3.5"/><path d="M4 7h3l1.5-2h7L17 7h3v11H4z"/>',
  calib: '<path d="M3 3h18v18H3z"/><path d="M3 9h18M3 15h18M9 3v18M15 3v18"/>',
  board:
    '<rect x="3.5" y="3.5" width="17" height="17" rx="1.5"/>' +
    '<circle cx="8" cy="8" r="1.4"/><circle cx="12" cy="8" r="1.4"/><circle cx="16" cy="8" r="1.4"/>' +
    '<circle cx="8" cy="12" r="1.4"/><circle cx="12" cy="12" r="1.4"/><circle cx="16" cy="12" r="1.4"/>' +
    '<circle cx="8" cy="16" r="1.4"/><circle cx="12" cy="16" r="1.4"/><circle cx="16" cy="16" r="1.4"/>',
  speckle:
    '<circle cx="7" cy="7" r="1.6"/><circle cx="13" cy="5.5" r="1.1"/><circle cx="18" cy="8" r="1.7"/>' +
    '<circle cx="5" cy="13" r="1.2"/><circle cx="11" cy="12" r="1.9"/><circle cx="17" cy="13.5" r="1.1"/>' +
    '<circle cx="8" cy="18" r="1.7"/><circle cx="14" cy="18.5" r="1.2"/><circle cx="19.5" cy="18" r="1.4"/>',
  'roi-rect': '<path d="M3 8V4h4M17 4h4v4M21 16v4h-4M7 20H3v-4"/><path d="M8 8h8v8H8z"/>',
  'roi-ellipse': '<path d="M3 8V4h4M17 4h4v4M21 16v4h-4M7 20H3v-4"/><ellipse cx="12" cy="12" rx="5" ry="4"/>',
  'roi-poly': '<path d="M12 3l8 6.5-3 9.5H7L4 9.5z"/>',
  'roi-lasso': '<path d="M20 10a8 6 0 1 1-6-5.8"/><path d="M14 4.2c-1.6.6-2.4 1.8-2 3"/><circle cx="20" cy="10" r="1"/>',
  'roi-invert': '<path d="M4 4h16v16H4z"/><path d="M4 20L20 4"/><path d="M4 4h8v8H4z" fill="currentColor" stroke="none"/>',
  'roi-crop': '<path d="M6 2v16h16"/><path d="M2 6h16v16"/><path d="M6 6h12v12H6z" stroke-dasharray="2 3"/>',
  run: '<path d="M7 5l11 7-11 7z"/>',
  pause: '<path d="M9 5v14M15 5v14"/>',
  reset: '<path d="M4 10a8 8 0 1 1 1.6 5"/><path d="M4 5v5h5"/>',
  cube: '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/>',
  map: '<path d="M3 5l6-2 6 2 6-2v16l-6 2-6-2-6 2z"/><path d="M9 3v16M15 5v16"/>',
  vec: '<path d="M4 20L18 6"/><path d="M12 6h6v6"/>',
  prof: '<path d="M3 18l5-9 4 5 4-11 5 15"/>',
  exp: '<path d="M12 3v12"/><path d="M7 10l5 5 5-5"/><path d="M4 20h16"/>',
  gear: '<circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M19.1 4.9L17 7M7 17l-2.1 2.1"/>',
  log: '<path d="M5 3h14v18H5z"/><path d="M8 8h8M8 12h8M8 16h5"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 8h.01"/>',
  clear: '<path d="M6 6l12 12M18 6L6 18"/>',
};

/**
 * The two workflows a 3D session has, and the toolbar each one shows.
 *
 * A calibration session and a DIC session want different buttons: a ROI is
 * meaningless before the rig is solved, and a target's row count is meaningless
 * after it. Commercial 3D-DIC tools put this switch at the top of the window for
 * the same reason -- the two halves of the job share a window and nothing else.
 * Clicking a workflow switches the strip *and* opens that workflow's import
 * dialog, because switching to it is how you start it.
 */
const WORKFLOWS = [
  { key: 'calib', l: '标定', i: 'calib', tt: '标定：选标定图像、设标定板、求解' },
  { key: 'speckle', l: '散斑', i: 'speckle', tt: '散斑图像：导入左右相机的图像对' },
];

const TOOLS = {
  calib: [
    { l: '标定板', i: 'board', act: 'board-spec', tt: '标定板：类型、行列数、实际间距' },
    { sep: 1 },
    // No 图像 button: the strip is already the calibration one, the workflow
    // button beside it opens the image dialog, and 求解 opens it too when
    // nothing is loaded. A fourth button would be a second name for the same
    // click -- and a four-character label does not fit the prototype's 40px.
    { l: '求解', i: 'run', act: 'calibrate', tt: '求解标定：已载入图像时直接计算 (F9)' },
    { l: '结果', i: 'map', act: 'calib-view', tt: '查看每个位姿的检测结果与最终标定结果' },
    { sep: 1 },
    { l: '重置', i: 'reset', act: 'reset-view', tt: '重置视图 (Home)' },
  ],
  board:
    '<rect x="3.5" y="3.5" width="17" height="17" rx="1.5"/>' +
    '<circle cx="8" cy="8" r="1.4"/><circle cx="12" cy="8" r="1.4"/><circle cx="16" cy="8" r="1.4"/>' +
    '<circle cx="8" cy="12" r="1.4"/><circle cx="12" cy="12" r="1.4"/><circle cx="16" cy="12" r="1.4"/>' +
    '<circle cx="8" cy="16" r="1.4"/><circle cx="12" cy="16" r="1.4"/><circle cx="16" cy="16" r="1.4"/>',
  speckle: [
    // A row of modes, not one "ROI" button and a dialog. A rectangle is what a
    // drag gives you for free; a circular specimen, a hole to exclude and a
    // clamp edge are the cases that make the other four worth having.
    { l: '矩形', i: 'roi-rect', act: 'roi-rect', tt: '矩形 ROI：在视口上拖一个框 (R)' },
    { l: '椭圆', i: 'roi-ellipse', act: 'roi-ellipse', tt: '椭圆 ROI：拖一个外接框 (E)' },
    { l: '多边形', i: 'roi-poly', act: 'roi-polygon', tt: '多边形 ROI：逐点单击，双击或 Enter 闭合 (P)' },
    { l: '套索', i: 'roi-lasso', act: 'roi-lasso', tt: '自由套索：按住拖出一圈 (L)' },
    // 裁剪 is a modifier, not a shape: while it is on, the next drawing is
    // *removed* from the ROI instead of replacing it.
    { l: '裁剪', i: 'roi-crop', act: 'roi-crop', tt: '裁剪：开着的时候，新画的形状会从 ROI 里挖掉 (C)' },
    { l: '反选', i: 'roi-invert', act: 'roi-invert', tt: '反选：把最后一个形状翻过来，只算它以外的点 (I)' },
    { l: '清除', i: 'clear', act: 'roi-clear', tt: '清除 ROI，回到全图' },
    { num: 1 },
    { step: 1 },
    { l: '计算', i: 'run', act: 'run', tt: '运行计算 (F9)：当前帧对参考帧' },
    { l: '暂停', i: 'pause', tt: '暂停 / 继续 (F10)' },
    { l: '重置', i: 'reset', act: 'reset-view', tt: '重置视图 (Home)' },
    { sep: 1 },
    { l: '三维', i: 'cube', dlg: 'D-061', tt: '3D 视图设置' },
    { l: '云图', i: 'map', dlg: 'D-062', tt: '云图设置' },
    { l: '矢量', i: 'vec', dlg: 'D-063', tt: '矢量图设置' },
    { l: '剖面', i: 'prof', dlg: 'D-064', tt: '剖面 / 切片' },
    { sep: 1 },
    { l: '导出', i: 'exp', dlg: 'D-020', tt: '导出结果表 (Ctrl+E)' },
  ],
};

/** The buttons every workflow keeps: they are about the window, not the job. */
const TOOLS_TAIL = [
  { l: '设置', i: 'gear', dlg: 'D-075', tt: '首选项 (Ctrl+,)' },
  { l: '日志', i: 'log', act: 'toggle-log', tt: '显示 / 隐藏底部停靠区' },
  { l: '关于', i: 'info', act: 'about', tt: '关于 hicorr' },
];

/* Commands that exist in this build. Everything else reports that it is not
 * wired yet, which is the difference between "not finished" and "broken" -- but
 * they stay clickable, because a menu bar with nine tenths of its entries greyed
 * out reads as a crippled program rather than an unfinished one. */
function runAction(act, label) {
  switch (act) {
    case 'open-sequence': return openSequence();
    case 'calibrate':
      // A 2D project has one camera: the calibration is a target setup, not a
      // rig solve, and that dialog is still a stub.
      return state.kind === 'stereo' ? stereoCalibrate() : notWired('标定板设置');
    case 'calib-images': return calibImages();
    case 'board-spec': return boardDialog();
    case 'calib-view': return showCalibResult();
    case 'open-speckle':
      return state.kind === 'stereo' ? openStereo() : openSequence();
    case 'close-sequence': return closeSequence();
    case 'run': return runCalculation();
    case 'reset-view': return [...state.viewports, state.resultVp].forEach((v) => v?.fit());
    case 'roi-rect': return armRoi('rect');
    case 'roi-ellipse': return armRoi('ellipse');
    case 'roi-polygon': return armRoi('polygon');
    case 'roi-lasso': return armRoi('lasso');
    case 'roi-crop': return toggleCrop();
    case 'roi-invert': return invertRoi();
    case 'roi-clear': return clearRoi();
    case 'open-stereo': return openStereo();
    case 'stereo-report': return stereoReport();
    case 'stereo-run': return stereoRun();
    case 'project-new': return projectNew();
    case 'project-open': return projectOpen();
    case 'project-save': return projectSave();
    case 'project-save-as': return projectSaveAs();
    case 'project-close': return projectClose();
    case 'toggle-log': return toggleBottom();
    case 'about': return showAbout();
    case 'quit':
      // Through the window API rather than the raw `plugin:window|close`
      // command, so the call keeps working if the command is renamed.
      return TAURI?.window?.getCurrentWindow
        ? TAURI.window.getCurrentWindow().close()
        : null;
    default: return notWired(label);
  }
}

function notWired(label) {
  log('debug', 'studio::command', `「${label}」尚未移植到新的前端。`);
  toast(`「${label}」尚未接线 —— 参数与算法都在，对话框还在移植。`);
}

function buildMenus() {
  const bar = $('#menubar');
  MENUS.forEach((menu) => {
    const node = el('div', 'menu', menu.l);
    const drop = el('div', 'dropdown');

    menu.i.forEach((item) => {
      if (item.sep) { drop.appendChild(el('div', 'sep')); return; }
      if (item.g) { drop.appendChild(el('div', 'grp', item.g)); return; }

      const row = el('div', 'mi');
      row.innerHTML = `<span>${esc(item.l)}</span><span class="k">${esc(item.k ?? '')}</span>`;
      row.onclick = (e) => {
        e.stopPropagation();
        $$('.menu').forEach((m) => m.classList.remove('open'));
        if (item.act) runAction(item.act, item.l);
        // A menu entry that names a dialog opens it if it exists. This is the
        // same table the panel rows use, so "计算参数…" and the 子区半径 row in
        // the panel cannot disagree about whether D-050 is ported.
        else if (DIALOGS[item.dlg]) DIALOGS[item.dlg]();
        else notWired(item.l);
      };
      drop.appendChild(row);
    });

    node.appendChild(drop);
    node.onclick = (e) => {
      const open = node.classList.contains('open');
      $$('.menu').forEach((m) => m.classList.remove('open'));
      if (!open) node.classList.add('open');
      e.stopPropagation();
    };
    bar.appendChild(node);
  });

  document.addEventListener('click', () => $$('.menu').forEach((m) => m.classList.remove('open')));
}

function buildToolbar() {
  const bar = $('#toolbar');
  bar.innerHTML = '';
  state.toolButtons = {};

  // The workflow segment: two buttons that stay put while the strip behind them
  // changes, so "which job am I in" is always answerable.
  const seg = el('div', 'tbwf');
  for (const workflow of WORKFLOWS) {
    const b = el(
      'button',
      'tb',
      `<svg viewBox="0 0 24 24">${ICONS[workflow.i]}</svg><span>${workflow.l}</span>`,
    );
    b.dataset.tip = workflow.tt;
    b.classList.toggle('on', state.workflow === workflow.key);
    b.onclick = () => enterWorkflow(workflow.key);
    seg.appendChild(b);
  }
  bar.appendChild(seg);
  bar.appendChild(el('div', 'tbsep'));

  const add = (tool) => {
    if (tool.sep) { bar.appendChild(el('div', 'tbsep')); return; }
    if (tool.num) { bar.appendChild(buildRadiusControl()); return; }
    if (tool.step) { bar.appendChild(buildStepControl()); return; }
    const b = el('button', 'tb', `<svg viewBox="0 0 24 24">${ICONS[tool.i]}</svg><span>${tool.l}</span>`);
    // `data-tip`, not `title`: the native tooltip would appear as well, a second
    // later, on top of the styled one.
    b.dataset.tip = tool.tt;
    if (tool.act) state.toolButtons[tool.act] = b;
    b.onclick = () => {
      if (tool.act) runAction(tool.act, tool.l);
      else if (DIALOGS[tool.dlg]) DIALOGS[tool.dlg]();
      else notWired(tool.l);
    };
    bar.appendChild(b);
  };

  (TOOLS[state.workflow] ?? TOOLS.speckle).forEach(add);
  bar.appendChild(el('div', 'tbsep'));
  TOOLS_TAIL.forEach(add);
}

/**
 * Point the toolbar and the result strip at `key`, without starting anything.
 *
 * Separate from `enterWorkflow` because loading images also decides the job: a
 * folder of target poses opened from the File menu must switch the strip to 标定,
 * or the ROI tools stay up over a calibration session.
 */
function setWorkflow(key) {
  if (state.workflow === key) return;
  state.workflow = key;
  buildToolbar();
  setStage(key === 'calib' ? 'calib' : 'speckle');
}

/**
 * Switch workflow, and start it.
 *
 * Switching *is* starting: the first thing either workflow needs is images, and
 * a user who clicked 标定 has already decided to calibrate. The dialog is
 * dismissible, so the cost of being wrong is one Escape. Clicking the workflow
 * already in force means "open the picker again", which is what a user does
 * after cancelling.
 */
function enterWorkflow(key) {
  setWorkflow(key);
  if (key === 'calib') calibImages();
  else openStereo();
}

/**
 * The subset radius, in the toolbar.
 *
 * It is here rather than only in the dialog because it is the one parameter a
 * user changes while looking at the frame: the whole point of the subset-window
 * overlay is to try 15, then 20, then 25 and watch the speckles per box change.
 * Opening a modal for each of those would put the frame behind a scrim.
 *
 * Two inputs rather than one: `subset_radius` really is two numbers, and a
 * control that can only set both at once would be a second, narrower way to
 * edit the same parameter. Both write through `plan_apply`, so the solver's own
 * validation is what rejects a bad value -- the toolbar does not have a second
 * opinion about what a legal radius is.
 */
function buildRadiusControl() {
  const wrap = el('div', 'tbnum');
  wrap.dataset.tip = '子区半径 RX × RY：改一下就能在 ROI 里看到子区窗口的变化 (Ctrl+R)';

  const mk = (axis) => {
    const input = el('input');
    input.type = 'number';
    input.min = 1;
    input.max = 512;
    input.step = 1;
    input.value = '20';
    input.dataset.axis = axis;
    input.onchange = () => commitRadius();
    input.onkeydown = (e) => {
      // The number box is inside the toolbar, so an arrow key must reach it
      // rather than stepping the frame under it.
      e.stopPropagation();
      if (e.key === 'Enter') input.blur();
    };
    return input;
  };
  const rx = mk('0');
  const ry = mk('1');
  state.radiusInputs = [rx, ry];

  const row = el('div', 'row');
  row.appendChild(rx);
  row.appendChild(el('span', 'x', '×'));
  row.appendChild(ry);
  wrap.appendChild(row);
  wrap.appendChild(el('span', 'cap', '子区'));
  return wrap;
}

/**
 * The POI spacing, next to the subset radius it defaults to.
 *
 * The number shown is the spacing in use, which for the automatic setting *is*
 * the subset radius -- so the two boxes agree until the user types something
 * else, and an empty box means "back to automatic". Showing the automatic value
 * instead of a placeholder is what makes the field readable: "auto" would hide
 * the one number the user came here to see.
 */
function buildStepControl() {
  const wrap = el('div', 'tbnum');
  wrap.dataset.tip = 'POI 步长（px）：留空表示自动（等于子区半径 RX）。改它会改变 POI 总数';

  const input = el('input');
  input.type = 'number';
  input.min = 1;
  input.max = 512;
  input.step = 1;
  input.value = '20';
  input.onchange = () => commitStep();
  input.onkeydown = (e) => {
    e.stopPropagation();
    if (e.key === 'Enter') input.blur();
  };
  state.stepInput = input;

  const row = el('div', 'row');
  row.appendChild(input);
  row.appendChild(el('span', 'x', 'px'));
  wrap.appendChild(row);
  wrap.appendChild(el('span', 'cap', '步长'));
  return wrap;
}

/** Put a spacing into the box without firing `onchange`. */
function writeStep(step) {
  if (state.stepInput && Number.isFinite(step)) state.stepInput.value = String(step);
}

/**
 * Send the spacing to the backend.
 *
 * An empty box clears the override rather than being refused: "automatic" has to
 * be reachable, and the alternative is a user who typed 25 once and can never
 * get the default back.
 */
async function commitStep() {
  const input = state.stepInput;
  if (!input || !TAURI) return;
  const raw = input.value.trim();
  const step = raw === '' ? null : Number(raw);

  if (step != null && (!Number.isFinite(step) || step < 1)) {
    toast('步长要在 1 px 以上；留空表示自动');
    writeStep(state.grid?.step ?? state.plan?.subset_radius?.[0]);
    return;
  }

  try {
    state.grid = await invoke('grid_set', { step });
  } catch (e) {
    log('error', 'studio::calc', `设置步长失败：${e}`);
    toast(String(e), 'err');
    writeStep(state.grid?.step ?? state.plan?.subset_radius?.[0]);
    return;
  }
  writeStep(state.grid?.step);
  log('info', 'studio::calc', step == null
    ? `步长回到自动（${fmtNum(state.grid?.step ?? 0, 1)} px）`
    : `步长设为 ${fmtNum(step, 1)} px，POI ${fmtInt(state.grid?.nx ?? 0)}×${fmtInt(state.grid?.ny ?? 0)}`);
  // A different lattice means different points, so the batch no longer describes
  // what is on screen.
  resetResult();
  state.left.draw();
  updateStatus();
}

/** Write the toolbar's radius into the plan, through the solver's validation. */
async function commitRadius() {
  if (!TAURI || !state.plan) return;
  const [rx, ry] = state.radiusInputs.map((i) => Math.round(Number(i.value)));
  if (!Number.isFinite(rx) || !Number.isFinite(ry) || rx < 1 || ry < 1) {
    writeRadius(state.plan.subset_radius);
    return;
  }
  if (rx === state.plan.subset_radius[0] && ry === state.plan.subset_radius[1]) return;

  const next = { ...state.plan, subset_radius: [rx, ry] };
  try {
    state.plan = await invoke('plan_apply', { plan: next });
  } catch (e) {
    log('error', 'studio::calc', `子区半径 ${rx}×${ry} 不接受：${e}`);
    toast(String(e), 'err');
    writeRadius(state.plan.subset_radius);
    return;
  }
  log('info', 'studio::calc', `子区半径设为 ${rx}×${ry} px`);
  // The lattice moves with the radius, so the subset-window overlay is stale
  // the moment this lands -- and so is any result computed at the old step.
  resetResult();
  await refreshGrid();
  writeStep(state.grid?.step);
  state.left.draw();
}

/** Put the plan's radius into the two inputs without firing `onchange`. */
function writeRadius(radius) {
  if (!state.radiusInputs || !radius) return;
  state.radiusInputs[0].value = radius[0];
  state.radiusInputs[1].value = radius[1];
}

/* ============================ tabs ============================ */

function wireTabGroups() {
  $$('.tabs[data-group]').forEach((group) => {
    group.addEventListener('click', (e) => {
      const button = e.target.closest('.tab');
      if (!button || !group.contains(button)) return;
      $$('.tab', group).forEach((t) => t.classList.remove('active'));
      button.classList.add('active');
      const ids = $$('.tab', group).map((t) => t.dataset.p).filter(Boolean);
      ids.forEach((id) => {
        const pane = document.getElementById(id);
        if (pane) pane.hidden = id !== button.dataset.p;
      });
    });
  });

  // The result viewport's tabs switch a canvas rather than a pane, and the strip
  // is *rebuilt* when the stage changes, so the handler is delegated: a listener
  // per button would be thrown away with the button.
  $('#vp-result .vphead')?.addEventListener('click', (event) => {
    const button = event.target.closest('.tab');
    if (button) selectResultTab(button.dataset.r);
  });
}

/**
 * The 图层 tab: four checkboxes over the two canvases.
 *
 * No per-canvas redraw bookkeeping -- a toggle redraws both, which is two
 * `drawImage` calls and cheaper than working out which canvas owns which layer.
 */
function wireLayers() {
  $$('#lt4 .kv input').forEach((box) => {
    box.addEventListener('change', () => {
      state.layers[box.closest('.kv').dataset.layer] = box.checked;
      state.left?.draw();
      state.resultVp?.draw();
    });
  });
}

/** Keep the 图层 row's point count in step with the run that produced it. */
function renderLayerCount() {
  const n = $('#layer-n');
  if (n) n.textContent = state.result ? `${state.result.pois.length} 点` : '';
}

/**
 * The handle between the camera row and the result viewport.
 *
 * Drag sets `--cam-row` in pixels; double-click (or the header's chevron)
 * collapses the result pane entirely. The collapse is a class rather than a
 * zero-height drag so that expanding puts back the height the user had chosen,
 * and the handle stays on screen in both states because it is the way back.
 */
function wireSplitter() {
  const center = $('#center');
  const handle = $('#vsplit');
  if (!center || !handle) return;

  handle.addEventListener('pointerdown', (event) => {
    if (event.button !== 0) return;
    event.preventDefault();
    handle.setPointerCapture(event.pointerId);
    handle.classList.add('dragging');
    const total = center.getBoundingClientRect().height;
    const resultH = $('#vp-result')?.getBoundingClientRect().height ?? 0;
    const startCam = total - resultH - 6;
    const startY = event.clientY;
    const move = (ev) => {
      // Floors on both panes: a result viewport too short to read and a camera
      // row too short to see are both worse than no drag at all.
      const next = Math.max(160, Math.min(total - 120, startCam + (ev.clientY - startY)));
      center.style.setProperty('--cam-row', `${Math.round(next)}px`);
    };
    const stop = () => {
      handle.classList.remove('dragging');
      handle.removeEventListener('pointermove', move);
      handle.removeEventListener('pointerup', stop);
      handle.removeEventListener('pointercancel', stop);
      state.left?.resize();
      state.right?.resize();
      state.resultVp?.resize();
    };
    handle.addEventListener('pointermove', move);
    handle.addEventListener('pointerup', stop);
    handle.addEventListener('pointercancel', stop);
  });

  handle.addEventListener('dblclick', () => toggleResultPane());
  $('#result-collapse')?.addEventListener('click', () => toggleResultPane());
}

/** Fold the result viewport away, or bring it back at the height it had. */
function toggleResultPane() {
  const center = $('#center');
  if (!center) return;
  state.resultCollapsed = !state.resultCollapsed;
  center.classList.toggle('result-collapsed', state.resultCollapsed);
  const chevron = $('#result-collapse');
  if (chevron) {
    chevron.textContent = state.resultCollapsed ? '▸' : '▾';
    chevron.title = state.resultCollapsed ? '展开结果视口' : '收起结果视口';
  }
  // The canvases were laid out at zero height. The resize observers fire on the
  // size change anyway; this makes the first frame after the click correct even
  // if they have not run yet.
  requestAnimationFrame(() => {
    state.left?.resize();
    state.right?.resize();
    state.resultVp?.resize();
  });
}

/**
 * The dialogs that exist, by the id the spec gives them.
 *
 * Everything else is still a stub. Keeping the ported ones in a table means the
 * menu, the toolbar and the panel rows all reach the same function without each
 * of them carrying a list of what is done.
 */
const DIALOGS = {
  'D-020': () => openExport('table'),
  'D-021': () => openExport('map'),
  'D-022': () => openExport('cloud'),
  'D-050': () => openCalcParams(),
  'D-053': () => openReferenceFrame(),
};

/**
 * The three exports, as one table.
 *
 * They differ only in what is written and which extension the picker offers, so
 * one dialog body serves all three. `rows` is a function because the map's
 * variable list has to be read after the module has loaded.
 */
const EXPORTS = {
  table: {
    title: '导出结果表',
    subtitle: '每行一个 POI · 列来自 correlator 自己的字段',
    ext: 'csv',
    filter: { name: 'CSV', extensions: ['csv'] },
    command: 'export_table',
    rows: () => [
      {
        kind: 'bool', path: 'all', label: '范围',
        text: '全部帧：每帧一个文件，文件名带帧号（单帧导出时文件就是你选的那个名字）',
      },
      {
        kind: 'note', tone: 'i',
        text: '列：x y u v ZNCC iteration convergence。没有「有效」列 —— 它是 ZNCC 与计划里的阈值比出来的，写进文件就等于把阈值复制一份到每个文件里。要用有效点，按 ZNCC 列筛，阈值就是计算参数里那个。',
      },
    ],
  },
  map: {
    title: '导出云图',
    subtitle: '一个变量，一张图 · 与视口里那张是同一张',
    ext: 'png',
    filter: { name: 'PNG / TIFF', extensions: ['png', 'tif', 'tiff'] },
    command: 'export_map',
    rows: () => [
      {
        kind: 'enum', path: 'variable', label: '变量',
        options: VARIABLES.map(([key]) => key), optionsKey: 'variable',
      },
      {
        kind: 'bool', path: 'all', label: '范围',
        text: '全部帧：每帧一张图，文件名带帧号',
      },
      {
        kind: 'note', tone: 'i',
        text: '图是 POI 栅格分辨率（一格一像素），不是原图分辨率：数据本来就是一张栅格，插值到原图大小只会让文件更大、不会让测量更多。没测到的格子是透明的，不是某个颜色 —— 那个颜色在色标里，但不在数据里。',
      },
    ],
  },
  cloud: {
    title: '导出点云',
    subtitle: 'PLY · x y z u v ZNCC',
    ext: 'ply',
    filter: { name: 'PLY', extensions: ['ply'] },
    command: 'export_cloud',
    rows: () => [
      {
        kind: 'bool', path: 'all', label: '范围',
        text: '全部帧：每帧一个文件，文件名带帧号',
      },
      {
        kind: 'note', tone: 'i',
        text: state.kind === 'stereo'
          ? '属性 x y z u v w ZNCC，单位 mm，在标定靶的坐标系里。三个坐标都测过，三个位移分量也都有。没在三个相机对上同时匹配到的点不写进文件 —— 补零会让点云看起来有一个不存在的表面。'
          : '属性 x y z u v ZNCC。z 恒为 0：这是 2D 测量，离面坐标没有测过，PLY 是三维格式、没有 z 就写不出来 —— 文件头的注释里写了这一句。参考帧与目标帧也在注释里；单位是 px，标定之前位移就是像素。',
      },
    ],
  },
};

/**
 * A file name to start the save picker on.
 *
 * One level *above* the sequence folder, because writing an image into the
 * folder that is the sequence adds a frame to it: `slice_paths` asks the decoder
 * rather than the file name, so an exported `map_u.png` would come back as frame
 * 13 the next time the folder is opened. The sequence folder's own name is
 * prefixed so the file still says where it came from.
 */
function exportDefaultPath(kind, draft) {
  const spec = EXPORTS[kind];
  const name = kind === 'map' ? `map_${draft.variable}` : kind === 'cloud' ? 'points' : 'table';
  const dir = state.sequence?.dir;
  if (!dir) return `${name}.${spec.ext}`;
  const parent = dir.replace(/[\\/][^\\/]+$/, '');
  const stem = dir.split(/[\\/]/).filter(Boolean).pop() ?? 'export';
  return `${parent || dir}/${stem}_${name}.${spec.ext}`;
}

/** D-020 / D-021 / D-022: pick a file, then write it. */
async function openExport(kind) {
  if (!TAURI) { notWired('导出'); return; }
  if (!state.batch?.stats.length) {
    toast('还没有计算结果：先运行一次计算');
    return;
  }
  const spec = EXPORTS[kind];
  const frame = state.frame;
  // The legend picker's labels are the same words; one table, not two.
  OPTION_LABELS.variable ??= Object.fromEntries(VARIABLES);

  openFormDialog({
    title: spec.title,
    subtitle: `${state.batch.stats.length} 帧 · 参考帧 ${state.batch.reference} · 当前第 ${frame} 帧`,
    value: { all: false, variable: state.variable },
    okLabel: '选择文件并导出',
    tabs: [{ label: '导出', rows: spec.rows() }],
    onOk: async (draft, api) => {
      let path;
      try {
        path = await TAURI.dialog.save({
          title: spec.title,
          defaultPath: exportDefaultPath(kind, draft),
          filters: [spec.filter],
        });
      } catch (e) {
        api.status(`保存对话框失败：${e}`, true);
        return false;
      }
      if (!path) {
        // Cancelling the picker is not an error; say so rather than closing as
        // if something had been written.
        api.status('已取消：没有选择文件', false);
        return false;
      }

      api.busy(true);
      try {
        const args = { path, frame, all: Boolean(draft.all) };
        if (kind === 'map') args.variable = draft.variable;
        // The 3D cloud is a different measurement, not a different format: its
        // `z` was measured and its displacement has three components. Writing it
        // through the 2D exporter would put `z = 0` on every point and say so in
        // the header, which is worse than refusing.
        const command =
          kind === 'cloud' && state.kind === 'stereo'
            ? 'stereo_export_cloud'
            : spec.command;
        if (kind === 'cloud' && state.kind === 'stereo' && !state.stereoBatch) {
          throw '还没有 3D 计算结果；先跑一次 3D 计算';
        }
        const report = await invoke(command, args);
        log('info', 'hicorr_io',
          `导出 ${report.files.length} 个文件 · 每个 ${fmtInt(report.points)} 点`);
        for (const file of report.files) log('info', 'hicorr_io', `  ${file}`);
        toast(`已导出 ${report.files.length} 个文件`);
      } catch (e) {
        api.busy(false);
        api.status(String(e), true);
        log('error', 'hicorr_io', `导出失败：${e}`);
        return false;
      }
      return true;
    },
  });
}

/**
 * D-050, in the tabs this build can honour.
 *
 * Four tabs, not six: 立体与视差 and 体积 describe plans this build cannot run,
 * and a form that edits a plan nothing will execute teaches the wrong rules.
 * The tabs that are here are the ones whose fields reach `run_dic2d`.
 */
async function openCalcParams() {
  if (!TAURI) {
    notWired('计算参数');
    return;
  }
  let plan;
  let options;
  try {
    [plan, options] = await Promise.all([invoke('plan_current'), invoke('plan_options')]);
  } catch (e) {
    toast(`读取计算参数失败：${e}`, 'err');
    return;
  }

  /**
   * `strain` is `Option<StrainConfig>`: `null`, or a whole object.
   *
   * A form cannot write `strain.subregion_radius` into `null`, and teaching the
   * builder about optional sub-objects would be one special case per optional
   * field. So the draft always carries an object plus a separate flag, and the
   * two are folded back into a plan on the way out. The flag never reaches Rust:
   * `plan_apply` decodes a `Dic2DPlan`, which has no such field.
   */
  const BLANK_STRAIN = {
    subregion_radius: 40,
    neighbor_min: 5,
    description: 'lagrangian',
    approximation: 'cauchy',
  };
  const asDraft = (value) => ({
    ...value,
    strain: value.strain ?? { ...BLANK_STRAIN },
    strainOn: value.strain != null,
    // `refresh_every` is `Option<usize>` and a number input cannot write `null`.
    // Zero means "never", which is the value the field cannot express on its
    // own -- the same fold as `strainOn`, for the same reason.
    refreshEvery: value.refresh_every ?? 0,
  });
  const asPlan = (draft) => {
    const out = { ...draft };
    out.strain = draft.strainOn ? draft.strain : null;
    delete out.strainOn;
    out.refresh_every = draft.refreshEvery > 0 ? draft.refreshEvery : null;
    delete out.refreshEvery;
    return out;
  };

  const frames = state.sequence?.frames.length ?? 0;
  const lastFrame = Math.max(0, frames - 1);

  openFormDialog({
    title: 'DIC 计算设置',
    subtitle: frames
      ? `${state.kind === 'stereo' ? '3D 双目' : '2D 单目'} · 参考帧 ${state.reference} · 一次算完 0…结束帧，不用逐帧点`
      : '尚未加载序列：参数可以先设，计算要等打开序列',
    value: { ...asDraft(plan), endFrame: lastFrame },
    okLabel: '开始计算',
    onReset: async () => ({ ...asDraft(await invoke('plan_defaults')), endFrame: lastFrame }),
    check: async (draft) => {
      const verdict = await invoke('plan_check', { plan: asPlan(draft) });
      const complaints = [...verdict.complaints];
      // The frame range is the dialog's own field, not the plan's: `Dic2DPlan`
      // has no notion of a sequence. It is checked here so that a bad range
      // disables 开始计算 instead of failing after the thread starts.
      if (draft.endFrame < state.reference) {
        complaints.push({
          field: 'endFrame',
          message: `参考帧是第 ${state.reference} 帧，结束帧不能比它早`,
        });
      }
      if (frames && draft.endFrame > lastFrame) {
        complaints.push({
          field: 'endFrame',
          message: `结束帧超出序列：共 ${frames} 帧，最大 ${lastFrame}`,
        });
      }
      return {
        complaints,
        derived: `将算第 0…${draft.endFrame} 共 ${draft.endFrame + 1} 帧 · ` +
          `子区 ${fmtInt(verdict.subset_pixels)} 像素 · 边缘裕量 ${verdict.edge_margin} px`,
      };
    },
    onOk: async (draft, api) => {
      await invoke('plan_apply', { plan: asPlan(draft) });
      // A result belongs to the plan that produced it. Keeping it across a
      // parameter change would leave a map on screen that no longer describes
      // anything the application would compute now.
      resetResult();
      await syncPlanState();
      log('info', 'studio::calc', '计算参数已更新；上一次结果已清除');
      if (!frames) {
        throw '还没有打开图像序列，无法计算';
      }
      return startBatch(draft, api);
    },
    onCancel: () => {
      if (!state.running) return false;
      invoke('cancel_run').then((asked) => {
        if (asked) log('warn', 'hicorr', '已请求停止：当前这一帧算完就停');
      }).catch((e) => log('error', 'hicorr', `停止失败：${e}`));
      return true;
    },
    tabs: [
      {
        label: '初值与插值',
        rows: [
          {
            kind: 'enum', path: 'initial_guess', label: '初始猜测',
            options: options.initial_guess, optionsKey: 'initial_guess', field: 'initial_guess',
            hint: '整像素猜测，之后由细化方法收到亚像素',
          },
          {
            kind: 'enum', path: 'interpolant', label: '插值方法',
            options: options.interpolant, optionsKey: 'interpolant', field: 'interpolant',
            hint: '局部 4×4 只与 IC-GN 一阶 / IC-LM 一阶相容',
          },
          {
            kind: 'note', tone: 'i',
            text: 'SIFT 是给大位移用的：FFT-CC 的窗口只有一个子区大，位移超过半子区就找不到峰。它比 FFT-CC 贵得多（2448×2048 上一帧 240 ms 对 5 ms），所以默认不单独用，而是走下面的「自适应」。',
          },
          {
            kind: 'bool', path: 'auto_guess', label: '自适应',
            text: '先用 FFT-CC；这一帧保住的点不到一半时，才用 SIFT 重跑这一帧。只有真正需要的那几帧付 SIFT 的代价 —— 判断依据是实测的保住率，不是预测。',
          },
        ],
      },
      {
        label: '迭代与收敛',
        rows: [
          {
            kind: 'enum', path: 'refinement', label: '细化方法',
            options: options.refinement, optionsKey: 'refinement', field: 'refinement',
          },
          { kind: 'float', path: 'convergence', label: '收敛阈值', min: 1e-10, max: 1, step: 1e-6, field: 'convergence' },
          { kind: 'int', path: 'max_iterations', label: '最大迭代次数', min: 1, max: 1000, field: 'max_iterations' },
          {
            kind: 'float', path: 'zncc_threshold', label: '有效 ZNCC 阈值',
            min: 0, max: 1, step: 0.01, field: 'zncc',
            hint: '0…1，默认 0.9',
          },
          {
            kind: 'note', tone: 'w',
            text: '这个阈值不丢弃任何位移：每个 POI 都保留细化算出的值。它只决定报告里的「有效」列，以及应变拟合允许用哪些点做邻居。它应当相对细化后的 ZNCC 来读 —— 同一批点在 FFT-CC 阶段可能只有 0.8，细化后是 0.9999。',
          },
        ],
      },
      {
        label: '应变',
        rows: [
          {
            kind: 'bool', path: 'strainOn', label: '启用应变计算',
            text: '关闭时不做应变，结果表只有位移',
          },
          { kind: 'float', path: 'strain.subregion_radius', label: '邻域半径', unit: 'px', min: 0.1, step: 1, field: 'strain_radius' },
          { kind: 'int', path: 'strain.neighbor_min', label: '最小邻居数', min: 1, max: 64, field: 'strain_neighbors' },
          {
            kind: 'enum', path: 'strain.description', label: '应变描述',
            options: options.strain_description, optionsKey: 'strain_description',
            hint: '结果按参考构型还是变形构型给出',
          },
          {
            kind: 'enum', path: 'strain.approximation', label: '应变近似',
            options: options.strain_approximation, optionsKey: 'strain_approximation',
          },
          {
            kind: 'note', tone: 'i',
            text: '平面拟合是三个未知数，所以至少 3 个邻居。半径要大到能盖住若干个 POI 间距，又不能大到把应变梯度抹平。关闭应变时，本页的数值不参与校验，也不会写进计划。',
          },
        ],
      },
      {
        label: '运行',
        rows: [
          {
            kind: 'text', label: '参考帧',
            value: frames
              ? `第 ${state.reference} 帧（用「计算 → 参考帧设置…」改）`
              : '尚未加载序列',
          },
          {
            kind: 'int', path: 'endFrame', label: '计算到第几帧',
            min: 0, max: lastFrame, field: 'endFrame',
            hint: '从第 0 帧一路算到这里；参考帧本身也会算，位移是 0',
          },
          {
            kind: 'int', path: 'refreshEvery', label: '参考帧更新周期', unit: '帧',
            min: 0, max: 100, field: 'refresh_every',
            hint: '0 = 不更新。整段对第 0 帧相关，位移一旦超过子区搜索窗就再也找不到',
          },
          {
            kind: 'bool', path: 'temporal_seed', label: '帧间种子',
            text: '每帧用上一帧的结果当初值（每点仍只依赖自己，不传播）',
          },
          { kind: 'bar' },
          {
            kind: 'note', tone: 'w',
            text:
              '参考帧更新是这一段序列能不能算完的关键。实测一段 30 帧拉伸：一直对第 0 帧相关，' +
              '末帧只剩 1 个有效点；每 5 帧换一次参考，末帧 2296 个，而且快 1.4 倍。' +
              // How the displacement is carried back to frame 0 is not the same
              // question in the two pipelines. A 2D run carries a shape function
              // and composes it affinely; a 3D run carries a displacement vector
              // and sums it, and separately retreats `ref_coor` so that
              // `tar - ref` still equals the accumulated displacement -- which is
              // what the strain fit reads. Saying "affine" in a 3D session
              // describes an operation that does not happen.
              (state.kind === 'stereo'
                ? '换参考后位移按向量累加回第 0 帧，参考坐标同时回退，报告里的数仍然是相对序列起点的累积量。'
                : '换参考后位移按仿射复合累加回第 0 帧，报告里的数仍然是相对序列起点的累积量。'),
          },
          {
            kind: 'note', tone: 'i',
            text: '一次算完整段序列，不是点一下算一帧。算完以后翻帧会自动显示那一帧的云图与结果表；时间轴页签里是每帧的平均 ZNCC。中途可以按「停止计算」，已经算完的帧会留下。',
          },
        ],
      },
    ],
  });
}

/**
 * D-053, the part of it this build can honour.
 *
 * 参考帧来源 / 帧号 / 当前帧 are real: `run_dic2d` takes the reference index as
 * an argument, so all three are just different values for it. 外部图像 and
 * 更新参考帧 are not -- the first needs an image outside the sequence, the
 * second needs a per-frame policy in the sequence loop, and neither exists.
 * They are shown disabled with the reason rather than omitted, because a user
 * who has read the spec should be able to see what is missing.
 */
function openReferenceFrame() {
  const frames = state.sequence?.frames.length ?? 0;

  openFormDialog({
    title: '参考帧设置',
    subtitle: frames
      ? `当前序列 ${frames} 帧 · 参考帧现在是第 ${state.reference} 帧`
      : '尚未加载序列；设置会在打开序列后生效',
    value: {
      source: state.reference === 0 ? 'first' : 'index',
      index: state.reference,
      update: 'never',
      compensate: true,
    },
    okLabel: '确定',
    onOk: (draft) => {
      const index =
        draft.source === 'first' ? 0
        : draft.source === 'current' ? state.frame
        : Math.round(draft.index);
      if (frames && (index < 0 || index >= frames)) {
        throw `第 ${index} 帧不在序列里（共 ${frames} 帧，合法范围 0…${frames - 1}）`;
      }
      state.reference = frames ? index : 0;
      renderTree();
      log('info', 'studio::project', `参考帧设为第 ${state.reference} 帧`);
      // The reference a result was computed against is part of what it means, so
      // a change invalidates it -- same reason a parameter change does.
      resetResult();
    },
    tabs: [
      {
        label: '参考帧',
        rows: [
          {
            kind: 'enum', path: 'source', label: '参考帧来源',
            options: ['first', 'index', 'current'],
            optionsKey: 'ref_source',
          },
          {
            kind: 'int', path: 'index', label: '帧号', min: 0,
            max: Math.max(0, frames - 1),
            hint: '仅「指定帧」使用',
          },
          {
            kind: 'text', label: '外部图像',
            value: '未接入：需要从序列之外读一张图作为参考',
          },
          {
            kind: 'text', label: '参考帧更新',
            value: `每 ${state.plan?.refresh_every ?? '—'} 帧（在「计算设置」里改）`,
            hint: '整段序列一直对第 0 帧相关，位移超过子区搜索窗之后就再也找不到',
          },
          {
            kind: 'bool', path: 'compensate', label: '累积位移补偿',
            text: state.kind === 'stereo'
              ? '已固定开启：换参考后位移按向量累加回第 0 帧，参考坐标同时回退，保证 tar − ref 仍等于累积位移'
              : '已固定开启：换参考后位移按仿射复合累加回原参考系，不是简单相加',
          },
          {
            kind: 'note', tone: 'i',
            text: '一次计算只比较两帧：参考帧与当前帧。参考帧取第 0 帧时，位移是相对序列起点的累积量；取中间某帧时，是相对那一帧的增量。批处理换参考之后，报告里的位移仍然是相对第 0 帧的累积量——增量只用来做下一帧的初值。',
          },
        ],
      },
    ],
  });
}

/**
 * Every `data-dlg` row either opens a real dialog or says it has not been ported.
 *
 * They used to be inert, which is worse than unavailable: a row that says
 * "显示设置 ⚙" and does nothing when clicked reads as a broken build. One
 * delegate here means a new `data-dlg` cannot silently become dead again, and
 * adding a dialog is one entry in `DIALOGS` rather than a listener per row.
 */
function wireDialogStubs() {
  document.addEventListener('click', (e) => {
    const row = e.target.closest('[data-dlg]');
    if (!row) return;
    const id = row.dataset.dlg;
    const ported = DIALOGS[id];
    if (ported) {
      ported();
      return;
    }
    // A `.kv` row reads "类型 未设置"; the label is the `<b>`, not the value.
    const label = (row.querySelector('b')?.textContent ?? row.textContent).trim();
    notWired(`${label || id}（${id}）`);
  });
}

function toggleBottom() {
  const bottom = $('#bottom');
  bottom.hidden = !bottom.hidden;
  // `#app`'s rows are a fixed `28px 40px 1fr 150px 24px`; hiding the fourth
  // child alone would leave its 150px track behind as a band of background.
  $('#app').classList.toggle('no-bottom', bottom.hidden);
}

/**
 * Let the bottom dock be dragged taller.
 *
 * 150px is four rows of the result table. A run over a full sequence produces
 * one row per frame, and reading those off a four-row window is not reading.
 * The height is written to `--bottom` on the root so the CSS grid track and the
 * handle cannot disagree about how tall the dock is.
 */
function wireBottomResize() {
  const bottom = $('#bottom');
  const root = document.documentElement;
  const MIN = 90;
  const MAX = () => Math.max(MIN, window.innerHeight - 320);
  let drag = null;

  const setHeight = (px) => {
    const h = Math.round(Math.min(MAX(), Math.max(MIN, px)));
    root.style.setProperty('--bottom', `${h}px`);
    // The canvases are absolutely positioned inside a flex body, so they do not
    // reflow on their own when the track changes size.
    state.viewports.concat(state.resultVp ?? []).forEach((v) => v?.resize?.());
    state.resultVp?.draw();
  };

  bottom.addEventListener('pointerdown', (e) => {
    // The handle is the band `#bottom::before` paints, 4px either side of the
    // dock's top edge. Anything lower belongs to the tab strip under it.
    if (e.clientY > bottom.getBoundingClientRect().top + 4) return;
    drag = { startY: e.clientY, startH: bottom.getBoundingClientRect().height };
    // `preventDefault` here is what stops the drag from turning into a text
    // selection across the panes it passes over.
    document.body.classList.add('resizing');
    e.preventDefault();
  });

  // On `window`, not on the dock. Pointer capture would also work -- the canvas
  // viewports use it and pan fine -- but a window listener cannot leave a
  // capture behind if the drag ends outside the window, and it costs nothing.
  window.addEventListener('pointermove', (e) => {
    if (!drag) return;
    setHeight(drag.startH - (e.clientY - drag.startY));
  });

  const end = () => {
    if (!drag) return;
    drag = null;
    document.body.classList.remove('resizing');
  };
  window.addEventListener('pointerup', end);
  window.addEventListener('pointercancel', end);
}

/**
 * The toolbar's stateful buttons.
 *
 * `.on` for "this is what the next gesture does", `.off` for "this does nothing
 * right now" -- two different questions that deserve two different looks. 清除
 * with no ROI is not a mode that is off, it is a button with nothing to do.
 */
const ROI_TOOLS = ['rect', 'ellipse', 'polygon', 'lasso'];

function refreshToolbar() {
  ROI_TOOLS.forEach((tool) => {
    state.toolButtons[`roi-${tool}`]?.classList.toggle('on', state.roiTool === tool);
  });
  // 裁剪 is a latch, not a mode with a gesture of its own: it stays lit while
  // the next drawings are meant to be cut out of the region, and it stays on
  // after one so that "box, then hole, then the glare patch" is three drags and
  // no re-clicking.
  state.toolButtons['roi-crop']?.classList.toggle('on', state.roiCrop);
  const parts = state.roi?.parts ?? [];
  state.toolButtons['roi-invert']?.classList.toggle('on', !!parts.at(-1)?.inverted);
  state.toolButtons['roi-invert']?.classList.toggle('off', parts.length === 0);
  state.toolButtons['roi-crop']?.classList.toggle('off', parts.length === 0);
  state.toolButtons['roi-clear']?.classList.toggle('off', parts.length === 0);
}

/**
 * Make one tab of a dock active and show only its pane.
 *
 * Used after a run finishes to bring the result table forward: the user asked
 * for numbers, and the log is not the answer to that question.
 */
function activateTab(group, paneId) {
  const strip = $(`.tabs[data-group="${group}"]`);
  if (!strip) return;
  $$('.tab', strip).forEach((tab) => {
    tab.classList.toggle('active', tab.dataset.p === paneId);
    const pane = document.getElementById(tab.dataset.p);
    if (pane) pane.hidden = tab.dataset.p !== paneId;
  });
}

/* ============================ viewport ============================ */

/**
 * A pan/zoom canvas over one image.
 *
 * `scale` is image pixels to CSS pixels and `ox`/`oy` the screen position of the
 * image's top-left corner, so `screen = image * scale + offset`. Storing the
 * transform that way rather than as a centre and a zoom keeps zoom-about-cursor
 * exact: the point under the cursor is solved for once and does not drift as the
 * scale changes.
 *
 * `extent` is the image-space size and does not require an image: the result
 * viewport has a coordinate system (the source frame's) but nothing to draw in
 * it until a map exists, and it wants the same pan and zoom the cameras have.
 */
class Viewport {
  constructor(canvas, overlay, options = {}) {
    this.cv = canvas;
    this.ctx = canvas.getContext('2d');
    this.overlay = overlay;
    this.label = options.label ?? '';
    this.img = null;
    this.extent = null;
    this.drawExtra = options.drawExtra ?? null;
    /** Called with the image-space point of a click that was not a drag. */
    this.onClick = options.onClick ?? null;
    /**
     * `'pan'`, or the shape the next gesture draws.
     *
     * A mode rather than a separate widget: the ROI is drawn where the frame
     * is, and a user who has to find another window to draw in has to look away
     * from the thing they are marking.
     */
    this.mode = 'pan';
    /** The shape being drawn right now, in image coordinates. */
    this.draft = null;
    /** Where the pointer is, for a polygon's rubber band to the next vertex. */
    this.cursor = null;
    /** Called with the finished shape, in image coordinates. */
    this.onRoi = options.onRoi ?? null;
    /**
     * A second fact for the overlay, appended to the zoom readout.
     *
     * The result viewport has two things to say -- where the pointer is, and
     * what is being plotted -- and one box to say them in. Two writers to the
     * same element means whichever runs last wins, which is how a map's range
     * ends up replaced by "zoom 59%" the moment the canvas resizes.
     */
    this.info = '';
    this.scale = 1;
    this.ox = 0;
    this.oy = 0;
    this.dragging = null;

    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    // Without this the overlay keeps whatever the markup put there, which is a
    // placeholder rather than a readout.
    this.readout(null);

    canvas.addEventListener('wheel', (e) => this.onWheel(e), { passive: false });
    canvas.addEventListener('pointerdown', (e) => this.onDown(e));
    canvas.addEventListener('pointermove', (e) => this.onMove(e));
    canvas.addEventListener('pointerup', (e) => this.onUp(e));
    canvas.addEventListener('pointercancel', (e) => this.onUp(e));
    canvas.addEventListener('dblclick', (e) => {
      // The second click of a double-click has already placed a vertex, so the
      // polygon is closed here rather than in `onDown`: closing on the first
      // click of a pair would make the last vertex unreachable.
      if (this.mode === 'polygon' && this.draft) {
        e.preventDefault();
        this.closePolygon();
        return;
      }
      if (this.mode !== 'pan') return;
      this.fit();
    });
    canvas.addEventListener('pointerleave', () => { this.readout(null); });
  }

  setImage(img) {
    this.img = img;
    this.extent = { w: img.naturalWidth, h: img.naturalHeight };
    this.fit();
  }

  /** Give the viewport a coordinate system with nothing to draw in it yet. */
  setExtent(w, h) {
    this.img = null;
    this.extent = { w, h };
    this.fit();
  }

  clear() {
    this.img = null;
    this.extent = null;
    this.draw();
    this.readout(null);
  }

  resize() {
    const rect = this.cv.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.cv.width = Math.max(1, Math.round(rect.width * dpr));
    this.cv.height = Math.max(1, Math.round(rect.height * dpr));
    this.draw();
  }

  get width() { return this.cv.width / (window.devicePixelRatio || 1); }
  get height() { return this.cv.height / (window.devicePixelRatio || 1); }

  /** Scale and centre so the whole frame is visible, never magnified past 1:1. */
  fit() {
    if (!this.extent) { this.draw(); return; }
    const s = Math.min(this.width / this.extent.w, this.height / this.extent.h, 1);
    this.scale = s || 1;
    this.ox = (this.width - this.extent.w * this.scale) / 2;
    this.oy = (this.height - this.extent.h * this.scale) / 2;
    this.draw();
    // The readout carries the zoom percentage, so it is stale the moment the
    // scale changes -- including on the first fit, which is when the overlay
    // would otherwise still read "未加载序列".
    this.readout(null);
  }

  zoomAt(sx, sy, factor) {
    if (!this.extent) return;
    const next = Math.min(64, Math.max(0.02, this.scale * factor));
    // Solve for the offset that keeps the image point under (sx, sy) fixed.
    const ix = (sx - this.ox) / this.scale;
    const iy = (sy - this.oy) / this.scale;
    this.scale = next;
    this.ox = sx - ix * this.scale;
    this.oy = sy - iy * this.scale;
    this.draw();
  }

  onWheel(e) {
    if (!this.extent) return;
    e.preventDefault();
    const rect = this.cv.getBoundingClientRect();
    // A trackpad reports small deltas continuously; a wheel reports ~100 per
    // notch. The exponential keeps both feeling like the same gesture.
    const factor = Math.exp(-e.deltaY * 0.0016);
    this.zoomAt(e.clientX - rect.left, e.clientY - rect.top, factor);
  }

  onDown(e) {
    if (!this.extent) return;
    this.cv.setPointerCapture(e.pointerId);
    const at = this.toImage(e);

    switch (this.mode) {
      case 'line':
        e.preventDefault();
        this.draft = { kind: 'line', x0: at.x, y0: at.y, x1: at.x, y1: at.y };
        this.draw();
        return;

      case 'rect':
      case 'ellipse':
        // Without this the drag also drags a text selection across the panes it
        // passes over, and the canvas is under a `<span>` that says the frame
        // number -- so the user sees the frame label highlighted instead of a
        // box.
        e.preventDefault();
        this.draft = { kind: this.mode, x0: at.x, y0: at.y, x1: at.x, y1: at.y };
        this.draw();
        return;

      case 'polygon':
        e.preventDefault();
        if (!this.draft) {
          this.draft = { kind: 'polygon', points: [[at.x, at.y]] };
        } else {
          const last = this.draft.points[this.draft.points.length - 1];
          // A double-click arrives as two `pointerdown`s in nearly the same
          // place; keeping both would leave a zero-length edge, which the
          // even-odd test tolerates but the drawing looks wrong with.
          if (Math.hypot(at.x - last[0], at.y - last[1]) > 2) {
            this.draft.points.push([at.x, at.y]);
          }
        }
        this.cursor = at;
        this.draw();
        return;

      case 'lasso':
        e.preventDefault();
        this.draft = { kind: 'polygon', points: [[at.x, at.y]] };
        this.draw();
        return;

      default:
        this.dragging = { x: e.clientX, y: e.clientY, ox: this.ox, oy: this.oy, moved: false };
        this.cv.classList.add('grab');
    }
  }

  /** Screen position to image coordinates. */
  toImage(e) {
    const rect = this.cv.getBoundingClientRect();
    return {
      x: (e.clientX - rect.left - this.ox) / this.scale,
      y: (e.clientY - rect.top - this.oy) / this.scale,
    };
  }

  onMove(e) {
    if (this.draft) {
      const at = this.toImage(e);
      if (this.draft.kind === 'polygon') {
        const last = this.draft.points[this.draft.points.length - 1];
        if (this.mode === 'lasso') {
          // One vertex per two image pixels. A sweep across a 640-pixel frame
          // is then at most 320 points -- enough to describe a curve, and small
          // enough that the point-in-polygon test stays a linear scan of a few
          // hundred edges rather than a few thousand.
          if (Math.hypot(at.x - last[0], at.y - last[1]) >= 2) {
            this.draft.points.push([at.x, at.y]);
            this.draw();
          }
        } else {
          this.cursor = at;
          this.draw();
        }
      } else {
        this.draft.x1 = at.x;
        this.draft.y1 = at.y;
        this.draw();
      }
      this.readout(at);
      return;
    }
    if (this.dragging) {
      // Two pixels of travel is a pan, not a click. Without the threshold every
      // click on a hand-held mouse lands a pixel off and reads as a drag, which
      // would make "click a POI to inspect it" work only by luck.
      if (Math.abs(e.clientX - this.dragging.x) + Math.abs(e.clientY - this.dragging.y) > 2) {
        this.dragging.moved = true;
      }
      this.ox = this.dragging.ox + (e.clientX - this.dragging.x);
      this.oy = this.dragging.oy + (e.clientY - this.dragging.y);
      this.draw();
      return;
    }
    if (!this.extent) return;
    const rect = this.cv.getBoundingClientRect();
    this.readout({
      x: (e.clientX - rect.left - this.ox) / this.scale,
      y: (e.clientY - rect.top - this.oy) / this.scale,
    });
  }

  onUp(e) {
    if (this.draft) {
      // A lasso closes on release; a click-to-place polygon waits for a
      // double-click or Enter, so releasing must not commit it -- otherwise the
      // first click would close a one-vertex "polygon".
      if (this.draft.kind === 'polygon' && this.mode !== 'lasso') return;
      this.finishDraft();
      return;
    }
    const wasClick = this.dragging && !this.dragging.moved;
    this.dragging = null;
    this.cv.classList.remove('grab');
    if (wasClick && this.onClick && e) {
      const rect = this.cv.getBoundingClientRect();
      this.onClick({
        x: (e.clientX - rect.left - this.ox) / this.scale,
        y: (e.clientY - rect.top - this.oy) / this.scale,
      });
    }
  }

  /** Hand the draft to `onRoi` and clear it. */
  finishDraft() {
    if (!this.draft) return;
    const finished = this.draft;
    this.draft = null;
    this.cursor = null;
    this.draw();
    this.onRoi?.(finished);
  }

  closePolygon() {
    if (this.draft?.kind === 'polygon') this.finishDraft();
  }

  /** Throw the draft away. Returns whether there was one. */
  cancelDraft() {
    if (!this.draft) return false;
    this.draft = null;
    this.cursor = null;
    this.draw();
    return true;
  }

  readout(point) {
    if (!this.overlay) return;
    if (!this.extent) {
      this.overlay.textContent = this.label || '未加载';
      return;
    }
    const { w, h } = this.extent;
    const parts = [`zoom ${Math.round(this.scale * 100)}%`];
    if (point && point.x >= 0 && point.y >= 0 && point.x < w && point.y < h) {
      parts.push(`(${point.x.toFixed(1)}, ${point.y.toFixed(1)})`);
    }
    parts.push(`${w}×${h}`);
    if (this.info) parts.push(this.info);
    this.overlay.textContent = parts.join(' · ');
  }

  draw() {
    const dpr = window.devicePixelRatio || 1;
    const { ctx } = this;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.cv.width, this.cv.height);
    if (!this.extent) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    if (this.img && state.layers.image) {
      // Nearest-neighbour above 1:1: a user who zoomed to 800% is inspecting
      // individual pixels, and a smoothed edge hides the very thing they are
      // looking at. Below 1:1 the opposite holds -- a downscaled frame is an
      // overview, and the browser's filter is a better one than dropping
      // samples.
      ctx.imageSmoothingEnabled = this.scale < 1;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(this.img, this.ox, this.oy,
        this.extent.w * this.scale, this.extent.h * this.scale);
    }

    this.drawExtra?.(ctx, this);

    // A one-pixel frame around the extent, so a dark frame on a dark theme still
    // has a visible edge.
    ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue('--border2').trim() || '#B4B2A9';
    ctx.lineWidth = 1;
    ctx.strokeRect(this.ox + 0.5, this.oy + 0.5,
      this.extent.w * this.scale - 1, this.extent.h * this.scale - 1);
  }
}

/* ============================ application state ============================ */

const state = {
  info: null,
  sequence: null,
  frame: 0,
  /** The frame every run correlates against. Frame 0 until D-053 exists. */
  reference: 0,
  resultView: 'rmap',
  viewports: [],
  left: null,
  right: null,
  /** The result viewport: image coordinates, no image, a map drawn into it. */
  resultVp: null,
  result: null,
  /** The 3D calibration in force, as the backend summarised it. */
  stereo: null,
  /** Which workflow the toolbar is showing: `'calib'` or `'speckle'`. */
  workflow: 'speckle',
  /** What the calibration target is. `auto` measures it from the images. */
  board: { auto: false, kind: 'dots', rows: 8, cols: 9, spacing: 3.5 },
  /**
   * The per-camera reprojection error, in pixels, above which a frame is left
   * out of the stereo solve.
   *
   * Asked for at 求解 time and remembered: 0.1 px is where a frame the target
   * sat still for separates from one it did not, and a folder that needs a
   * looser bar is a folder that will need it again.
   */
  calibThreshold: 0.1,
  /** Which stage the window is in: `'speckle'` or `'calib'`. */
  stage: 'speckle',
  /** Whether the result viewport is folded away to give the cameras the height. */
  resultCollapsed: false,
  /** The last calibration's per-pose report, or null. */
  calib: null,
  /**
   * Every calibration solved this session, one per tree node: the tree's 标定
   * branch shows `标定 #1 #2 …`, each expandable to its pose images and its
   * 内参/外参/RMS. The backend keeps every rig for the same reason.
   */
  calibs: [],
  /** Whether the 标定 branch in the project tree is expanded. */
  calibOpen: false,
  /** Which of `state.calibs` the session is looking at (backend rig id). */
  activeCalib: null,
  /**
   * Speckle sequences imported this session, one per tree node in the 散斑
   * tab: different specimen / different batch / different project, each with
   * its own frames and its own runs.
   */
  speckles: [],
  /** Which of `state.speckles` the session is looking at. */
  speckleActive: -1,
  /** Bumped per speckle-tree rebuild, so a chunked listing knows to stop. */
  spkGen: 0,
  /** The pose the 标定结果 chart highlights: the frame in the viewports. */
  pose: 0,
  /** Detections for the frame in the viewports: `{ pose, left, right }`. */
  overlay: null,
  /** The last reconstructed cloud: `[x, y, z, zncc]` per point, in mm. */
  cloud: null,
  /** Its bounding box, so a redraw does not recompute it. */
  cloudBounds: null,
  /** The plan in force, as last read from the backend. */
  plan: null,
  /** The region of interest, or null for the whole frame. Owned by the backend. */
  roi: null,
  /** Which ROI shape the next gesture draws: null, or rect / ellipse / polygon / lasso. */
  roiTool: null,
  /** Whether the next drawing crops the ROI instead of replacing it. */
  roiCrop: false,
  /** The POI lattice the plan in force would use, for the subset-window overlay. */
  grid: null,
  /** The two radius inputs in the toolbar. */
  radiusInputs: null,
  /** The POI-spacing input in the toolbar. */
  stepInput: null,
  /** Whether the 图像序列 node in the tree is expanded. */
  treeOpen: true,
  /** Bumped per tree rebuild, so a chunked frame listing knows to stop. */
  treeGen: 0,
  /** The tree row currently marked selected, so only two rows change per step. */
  treeSelected: null,
  treeRef: null,
  /** Row elements by frame index, so a frame step is not a tree rebuild. */
  treeRows: new Map(),
  /** Toolbar buttons by action, so their on/off state can be refreshed. */
  toolButtons: {},
  variable: 'u',
  mapImage: null,
  // Which camera's image the 云图 tab draws in a stereo session.
  mapView: 0,
  mapInfo: null,
  /** Raster cell -> index into `state.result.pois`, rebuilt per frame. */
  poiIndex: null,
  /** 矢量: draw every Nth POI (0 = auto) and the length scale (0 = auto). */
  vecEvery: 0,
  vecScale: 0,
  /** What the vector layer decided, for the overlay readout. */
  vecInfo: null,
  /** 剖面: the sample line in image coordinates, or null. */
  profile: null,
  /** 曲线: the series for the selected POI, and which POI it is for. */
  curve: null,
  curveFor: -1,
  /** `'dic2d'` or `'stereo'`: which shell is up. */
  kind: 'dic2d',
  /** The right camera's sequence, when the mode is stereo. */
  rightSequence: null,
  /**
   * What the session's sequence *is*: `'calib'` for a folder of target poses,
   * `'speckle'` for a specimen.
   *
   * Both are sequences of stereo pairs and both go through `adoptSequence`, so
   * without this the two trees cannot know which of them owns the frame list --
   * and the 标定 tab would list a specimen's frames under a heading that says
   * the images are the target.
   */
  sequenceRole: 'speckle',
  /**
   * The calibration folder the dialog loaded, waiting for 求解.
   *
   * `{ layout, first, second, flags }`, or null. The dialog loads and this
   * remembers; the toolbar's 求解 is what solves. Re-picking the folder is
   * therefore not part of re-solving -- changing the board and solving again
   * must not open a file picker.
   */
  pendingCalib: null,
  /** The open project, or null when the window is working on a bare folder. */
  project: null,
  /** The last batch: per-frame stats, no POI rows. Null before the first run. */
  batch: null,
  /** The last 3D sequence batch: per-frame stats + the frames' clouds live
   * behind stereo_frame. Null before the first stereo run. */
  stereoBatch: null,
  /** Which 3D frame the viewport is showing.
   *
   * Kept because the pipeline panel reports the *displayed* frame's epipolar
   * residual and stage times: the batch holds all of them, and reading the last
   * one would describe a frame the user is not looking at. */
  stereoFrameIndex: null,
  /** The selected 3D point's history (stereo_series): u, v, w, z per frame. */
  curve3d: null,
  curve3dFor: -1,
  /** Whether a batch is running right now. */
  running: false,
  /** The frame the batch is on, while it runs. */
  runProgress: null,
  /**
   * What the 图层 tab has switched on.
   *
   * One record read by the two draw paths, rather than a flag per canvas: the
   * checkbox and the thing it hides have to agree, and two places to set a flag
   * is two places to forget.
   */
  layers: { image: true, map: true, roi: true, grid: true, subsets: true },
  images: new Map(), // path -> HTMLImageElement, so a revisit does not re-decode
  pending: new Map(), // path -> Promise, so two viewports asking do not decode twice
};

/* ============================ sequence ============================ */

async function openSequence() {
  if (!TAURI) { toast('未在 Tauri 中运行：无法打开文件。', 'err'); return; }
  // A file picker, for the reason `pickImages` gives: a folder picker shows no
  // files, so a folder of images looks empty.
  const picked = await pickImages('选择图像序列中的任意一张（同文件夹的都会载入）');
  if (!picked) return;
  await loadSequence(picked.dir);
}

async function loadSequence(dir) {
  log('info', 'studio::import', `正在读取序列 ${dir}`);
  setStatusState('busy', '读取中');
  // A single-folder import has no right camera; keeping a previous pair's
  // right sequence would leave the right viewport describing frames the user
  // did not import -- and would attach them to this speckle's tree node.
  state.rightSequence = null;
  try {
    await adoptSequence(await invoke('open_sequence', { dir }));
  } catch (e) {
    log('error', 'studio::import', String(e));
    toast(String(e), 'err');
    setStatusState('err', '读取失败');
  }
}

/** Take over a sequence the backend already has open. */
/**
 * Take on a sequence.
 *
 * `keepRoi` is for the one caller that has just installed a ROI in the backend
 * and is about to read it back: opening a project. Everywhere else -- importing
 * a folder -- the region belongs to the images that were there and has to go.
 */
async function adoptSequence(info, { keepRoi = false, speckle = true } = {}) {
  state.sequence = info;
  state.sequenceRole = speckle ? 'speckle' : 'calib';
  state.frame = 0;
  state.reference = 0;
  state.images.clear();
  state.pending.clear();
  // The detections are the previous folder's: a new sequence has no overlay
  // until something asks for one, and leaving the old dots up would draw them
  // over a different target.
  state.overlay = null;
  resetResult();
  if (!keepRoi) await dropRoi();

  // The backend is the one that knows how many cameras the session holds, and
  // a page that only ever sets `rightSequence` from an import dialog leaves the
  // right viewport empty on every other way in -- a folder named on the command
  // line, a project restored at boot. Asking is one call and it makes the two
  // viewports agree with the session rather than with the last dialog.
  if (state.kind === 'stereo' && !state.rightSequence) {
    try { state.rightSequence = await invoke('view_sequence', { view: 1 }); } catch (e) { /* one camera */ }
  }

  // Every adopted speckle sequence is a node in the 散斑 tree -- except a
  // calibration's images, which belong to the 标定 tree (calibration folders
  // and specimen folders are different things and the trees say so).
  if (speckle && info?.dir) {
    registerSpeckle({ dir: info.dir, second: state.rightSequence?.dir ?? null, frames: info.frames.length });
  }

  log('info', 'hicorr_project',
    `图像序列 ${info.frames.length} 帧 · ${info.width}×${info.height}`);
  setStatusState('ok', '就绪');
  renderTree();
  renderSpeckleTree();
  renderTimeline();
  await refreshGrid();
  // The spacing box shows the number in use, and the lattice only exists once
  // there is a frame to put it on -- so it is written here, not in
  // `syncPlanState`, which at boot runs before the sequence is adopted.
  writeStep(state.grid?.step);
  // The result viewport is in the frame's coordinates even before there is a
  // map, so that switching to it does not change the scale under the user.
  state.resultVp?.setExtent(info.width, info.height);
  await showFrame(0);
}

/**
 * Drop the last run.
 *
 * A result belongs to the pair it was computed from. Keeping it across a
 * sequence change would leave a map on screen that no longer describes anything
 * the application is showing.
 */
function resetResult() {
  state.result = null;
  state.poiIndex = null;
  // The batch belongs to the plan and the ROI that produced it. Keeping its
  // stats after either changes would leave a timeline describing a run the
  // application would not repeat.
  state.batch = null;
  state.mapImage = null;
  state.mapInfo = null;
  state.selectedPoi = null;
  renderResults();
  // The canvases are not part of the DOM, so clearing `mapImage` does not
  // clear the pixels. Without this the last map stays on screen after the
  // parameters that produced it have been replaced.
  state.resultVp?.draw();
}

/* ============================ the work mode ============================ */

/**
 * Put up the shell for `kind`.
 *
 * The two shells are the same document with one class and one viewport
 * different, which is the point: the 2D path keeps every line it had, and stereo
 * adds a camera rather than a second window. What must not happen is a 2D
 * project showing a second camera that has nothing to put in it.
 */
function applyMode(kind) {
  state.kind = kind;
  const stereo = kind === 'stereo';
  const center = $('#center');
  if (center) center.classList.toggle('two-d', !stereo);

  const cameraTitle = document.querySelector('#vp-l .vphead>span');
  const rightTitle = document.querySelector('#vp-r .vphead>span');
  const resultTitle = document.querySelector('#vp-result .vphead>span');
  if (cameraTitle) cameraTitle.textContent = stereo ? '视口 ① 左相机' : '视口 ① 相机 Camera';
  if (rightTitle) rightTitle.textContent = '视口 ② 右相机';
  if (resultTitle) {
    resultTitle.textContent = stereo ? '视口 ③ 结果视图' : '视口 ② 结果视图';
  }

  // The cloud's colouring control lives in the result viewport's own header,
  // because it only means anything while that viewport is showing a cloud.
  const head = document.querySelector('#vp-result .vphead');
  if (head) {
    let picker = head.querySelector('#cloud-var');
    if (stereo) {
      if (!picker) {
        picker = document.createElement('select');
        picker.id = 'cloud-var';
        picker.title = '点云的着色变量';
        for (const [key, label] of CLOUD_VARIABLES) {
          const option = document.createElement('option');
          option.value = key;
          option.textContent = label;
          picker.appendChild(option);
        }
        picker.addEventListener('change', () => {
          state.cloudVariable = picker.value;
          state.resultVp?.draw();
          updateResultOverlay();
        });
        head.appendChild(picker);
      }
      picker.value = state.cloudVariable ?? 'magnitude';
    } else if (picker) {
      picker.remove();
    }
  }

  if (stereo) {
    // Created only now: a viewport over a `display:none` parent gets a 0x0
    // backing store and a ResizeObserver that never fires.
    if (!state.right) {
      state.right = new Viewport($('#cv-r'), $('#ov-r'), {
        label: '未加载右相机序列',
        drawExtra: drawCalibOverlay,
      });
    }
    state.rightSequence = state.rightSequence ?? null;
    state.viewports = [state.left, state.right].filter(Boolean);
  } else {
    state.right = null;
    state.rightSequence = null;
    state.viewports = [state.left].filter(Boolean);
  }

  refreshToolbar();
  renderTree();
  renderSpecklePanel();
  // The result strip is part of the mode: a 2D project has no cloud to show and
  // a 3D one has no map. Redrawing it here is what keeps the tabs and the
  // pipeline in agreement.
  setStage(state.stage === 'calib' ? 'calib' : 'speckle');
  state.left?.resize();
  state.right?.resize();
  state.resultVp?.resize();
}

/**
 * Refuse a 3D action in a 2D session.
 *
 * The mode is chosen once, at startup, and it decides the whole shell: how many
 * viewports exist, which result tabs are offered, which pipeline a 计算 runs and
 * which batch the backend keeps. Changing it mid-session leaves a window whose
 * panels, tabs and backend session disagree with each other.
 *
 * The old code did exactly that -- silently, every time a stereo folder was
 * opened -- so a 2D session could end up with a right-hand viewport it never
 * asked for and a result strip offering a point cloud it cannot produce. A
 * refusal that says how to get what you asked for is better than a switch nobody
 * requested.
 */
function requireStereo(what) {
  if (state.kind === 'stereo') return true;
  toast(`${what}要在 3D-DIC 模式下用：重开软件，在启动时选 3D-DIC`, 'err');
  log('error', 'studio::app', `${what}：当前是 2D-DIC 模式，拒绝执行`);
  return false;
}

/**
 * The startup question: which pipeline is this session about.
 *
 * A modal rather than a menu item, because it decides the whole shell and the
 * answer cannot be changed by accident. It is asked only when nothing is open --
 * a project already knows what kind it is.
 */
function showModePicker() {
  const box = el('div');
  box.id = 'modepick';
  box.innerHTML = `
    <div class="modebox">
      <h2>选择工作模式</h2>
      <p>两种模式的界面不同：2D 只有一台相机；3D 要两台相机，而且必须先标定才能出三维坐标。</p>
      <div class="modes">
        <button data-kind="dic2d"><b>2D-DIC</b><span>单相机 · 面内位移与应变</span></button>
        <button data-kind="stereo"><b>3D-DIC</b><span>双相机 · 先标定，再重建</span></button>
      </div>
      <p class="hint">打开项目时会按项目里记的类型自动切换。</p>
    </div>`;
  document.body.appendChild(box);
  box.addEventListener('click', async (event) => {
    const button = event.target.closest('button[data-kind]');
    if (!button) return;
    await chooseMode(button.dataset.kind);
    box.remove();
  });
}

async function chooseMode(kind) {
  if (TAURI) {
    try {
      await invoke('set_mode', { kind });
    } catch (e) {
      log('error', 'studio::app', `设置工作模式失败：${e}`);
    }
  }
  applyMode(kind);
  log('info', 'studio::app', kind === 'stereo'
    ? '3D-DIC：用「文件 → 导入图像对…」选左右两个文件夹'
    : '2D-DIC：用「文件 → 导入图像序列…」选一个图像文件夹');
}

/* ============================ the project ============================ */

/**
 * The project is what makes the parameters and the ROI outlive the window.
 *
 * Without one the window works on a bare folder: images load, a run works, and
 * everything is gone when the process ends. That is the state every session
 * used to start in, and it is why the file menu's five items are the first thing
 * that has to be real.
 */
/**
 * Import a stereo pair: one folder per camera.
 *
 * Two pickers rather than one "pair folder" convention. The `L/` + `R/` layout
 * exists in `hicorr-project` for projects that were set up that way, but a user
 * with two folders already on disk should not have to reorganise them.
 */
async function openStereo() {
  if (!TAURI) { notWired('导入图像对'); return; }
  pairDialog({
    title: '导入散斑图像',
    intro:
      '左、右两个文件夹各点一次列头选目录。两边的帧数必须相同，按序号配对——' +
      '第 7 帧对第 7 帧，不是按文件名。',
    mode: 'speckle',
    okLabel: '导入',
    onOk: (picked) => loadSpeckleImages(picked),
  });
}

/**
 * Put the chosen speckle pair on screen.
 *
 * The counterpart of `loadCalibImages`, and separate from the dialog for the
 * same reason: the dialog asks *which images*, this opens them, and a second
 * entry point that only has the folders (a test, a future project restore)
 * should not have to build a dialog to get here.
 */
async function loadSpeckleImages({ layout, first, second, rows }) {
  if (!first || (layout === 'split' && !second)) {
    toast(layout === 'split' ? '两个文件夹都要选' : '先选一个文件夹', 'err');
    return;
  }
  let infos;
  try {
    infos = await invoke('open_stereo', {
      first,
      second: layout === 'split' ? second : null,
    });
  } catch (e) {
    log('error', 'hicorr_io', `导入图像对失败：${e}`);
    toast(String(e), 'err');
    return;
  }
  if (!requireStereo('导入图像对')) return;
  state.rightSequence = infos[1] ?? null;
  await adoptSequence(infos[0]);
  setWorkflow('speckle');
  setStage('speckle');
  log('info', 'hicorr_io',
    `图像对 ${infos[0].frames.length} 帧（选中 ${rows.length}）· 左 ${infos[0].dir} · 右 ${infos[1]?.dir ?? '—'}`);
}

async function projectNew() {
  if (!TAURI) { notWired('新建项目'); return; }
  const path = await pickFolder('新建项目：选择存放目录', state.sequence?.dir);
  if (!path) return;
  try {
    state.project = await invoke('project_new', { path, name: null });
  } catch (e) {
    log('error', 'studio::project', `新建项目失败：${e}`);
    toast(String(e), 'err');
    return;
  }
  log('info', 'studio::project', `新建项目「${state.project.name}」→ ${state.project.path}`);
  renderTree();
}

async function projectOpen() {
  if (!TAURI) { notWired('打开项目'); return; }
  const path = await pickFolder('打开项目：选择项目文件夹', state.sequence?.dir);
  if (!path) return;

  let opened;
  try {
    opened = await invoke('project_open', { path });
  } catch (e) {
    log('error', 'studio::project', `打开项目失败：${e}`);
    toast(String(e), 'err');
    return;
  }

  state.project = opened.project;
  log('info', 'studio::project',
    `打开项目「${opened.project.name}」→ ${opened.project.path}` +
    `（${opened.project.sequences} 条序列）`);

  if (opened.sequence) {
    // `keepRoi`: the backend installed the project's region before returning,
    // and `adoptSequence` would otherwise clear it on its way to the same
    // place -- the ROI came back and was wiped in the next statement.
    await adoptSequence(opened.sequence, { keepRoi: true });
    // Then read the plan and the ROI back out, so the radius inputs, the status
    // bar and the subset overlay all show the project's values rather than the
    // ones the window happened to be carrying.
    await syncPlanState();
    log('info', 'studio::calc', '已恢复项目里的计算参数与 ROI');
  } else {
    // A project with no sequence yet. The images it used to show are not this
    // project's, so they go.
    await closeSequence();
  }
  renderTree();

  // Results that came back with the project. `fresh` means the file still
  // describes these parameters, this region and these images -- the backend
  // already decided, and only then installed the batch.
  const saved = opened.results;
  if (saved?.verdict?.state === 'fresh') {
    state.batch = await invoke('batch_report').catch(() => null);
    // The restored run belongs to the sequence this project holds, which
    // adoptSequence just registered as the active speckle.
    adoptRun(state.batch);
    log('info', 'hicorr_io', `已恢复 ${saved.frames} 帧结果，不用重算`);
    renderTimeline();
    await showResultFor(state.frame);
  } else if (saved?.verdict?.state === 'stale') {
    log('warn', 'hicorr_io',
      `项目里存着 ${saved.frames} 帧结果，但不能用：${saved.verdict.reason}`);
  }
}

async function projectSave() {
  if (!TAURI) { notWired('保存项目'); return; }
  if (!state.project) {
    // 保存 with no project is 另存为: refusing would be a dead end, because the
    // only other way to get a project is the 新建 item two rows up.
    await projectSaveAs();
    return;
  }
  try {
    state.project = await invoke('project_save');
  } catch (e) {
    log('error', 'studio::project', `保存项目失败：${e}`);
    toast(String(e), 'err');
    return;
  }
  log('info', 'studio::project', `项目已保存：${state.project.path}`);
  renderTree();
}

async function projectSaveAs() {
  if (!TAURI) { notWired('项目另存为'); return; }
  const path = await pickFolder('项目另存为：选择目录', state.project?.path);
  if (!path) return;

  // With no project open this *is* 新建项目: the user has picked a folder and
  // expects a project in it. Sending `project_save_as` and getting "还没有项目"
  // back leaves them holding a folder they just chose and nothing written.
  const creating = !state.project;
  try {
    state.project = creating
      ? await invoke('project_new', { path, name: null })
      : await invoke('project_save_as', { path });
  } catch (e) {
    log('error', 'studio::project', `${creating ? '新建' : '另存为'}失败：${e}`);
    toast(String(e), 'err');
    return;
  }
  log('info', 'studio::project',
    `项目已${creating ? '新建' : '另存为'}：${state.project.path}`);
  renderTree();
}

async function projectClose() {
  if (!state.project) {
    toast('现在没有打开项目。');
    return;
  }
  await invoke('project_close').catch(() => {});
  log('info', 'studio::project', `已关闭项目「${state.project.name}」`);
  state.project = null;
  // The images stay open: closing a project is not closing the folder.
  renderTree();
}

/**
 * A directory picker that answers with a path or null.
 *
 * `start` is where the dialog opens. For a project that is the folder holding
 * the images: a project almost always lives beside them, so opening the picker
 * in Documents and making the user navigate to their data is a step for nothing.
 */
async function pickFolder(title, start) {
  let picked;
  try {
    picked = await pickDirectory({ directory: true, multiple: false, title, defaultPath: start });
  } catch (e) {
    log('error', 'studio::project', `文件夹选择器失败：${e}`);
    toast(String(e), 'err');
    return null;
  }
  if (!picked) return null;
  return typeof picked === 'string' ? picked : picked.path ?? picked;
}

async function closeSequence() {
  if (!state.sequence) return;
  await invoke('close_sequence').catch(() => {});
  state.sequence = null;
  state.images.clear();
  state.pending.clear();
  await dropRoi();
  state.left?.clear();
  state.right?.clear();
  state.resultVp?.clear();
  resetResult();
  log('info', 'studio::app', '项目已关闭');
  renderTree();
  renderTimeline();
  setStatusState('ok', '就绪');
  updateStatus();
}

/**
 * Forget the ROI when the frames underneath it change.
 *
 * A ROI is a rectangle in one sequence's pixel grid. Carrying it into another
 * sequence would leave a box around whatever happens to sit at those
 * coordinates in the new frames, and the next run would quietly measure the
 * wrong region -- worse than having to draw the box again.
 */
async function dropRoi() {
  const had = state.roi?.parts.length;
  state.roi = null;
  state.roiCrop = false;
  armRoi(null);
  refreshToolbar();
  try {
    await invoke('roi_set', { roi: null, dims: null });
  } catch (e) {
    log('warn', 'studio::roi', `清除 ROI 失败：${e}`);
  }
  if (had) log('info', 'studio::roi', '换了图像序列，旧 ROI 已作废');
}

/**
 * Which frame the page is *trying* to show.
 *
 * `showFrame` is asynchronous twice over -- decode the PNG, then fetch that
 * frame's result -- and the arrow keys fire faster than either. Without this
 * token, holding the right arrow leaves the tree on frame 9, the table on frame
 * 8 and the status bar on frame 0, because each `await` that happens to finish
 * last wins its own piece of the page.
 */
let frameToken = 0;

async function showFrame(index) {
  if (!state.sequence) return;
  const count = state.sequence.frames.length;
  if (index < 0 || index >= count) return;
  state.frame = index;
  // In the calibration workflow the frame *is* the pose, so stepping through
  // the tree steps through the detections -- but only when the viewports are
  // showing the folder the rig was solved from. A specimen pair, or a second
  // calibration folder loaded before it is solved, must not get the first
  // rig's dots drawn over it.
  const rig = state.calibs.find((c) => c.id === state.activeCalib);
  if (state.calib && state.sequenceRole === 'calib' && sameDir(rig?.dir, state.sequence?.dir)) {
    loadOverlay(index);
  }
  const token = ++frameToken;

  $('#badge-l').textContent = `第 ${index} 帧`;
  setStatusState('busy', '解码中');

  try {
    const img = await loadImage(index);
    // A newer frame was asked for while this one was decoding. Dropping the
    // image is the point: drawing it would put frame 8's pixels under a
    // viewport header that already says 9.
    if (token !== frameToken) return;
    state.left.setImage(img);
    // The right camera is loaded here rather than in its own pass: both
    // viewports must show the same frame, and a second frame token would let
    // them disagree. Its failure is its own, though -- a right-hand frame that
    // will not decode must not be reported as "frame N failed", because the
    // left one is on screen and the run behind it is still valid.
    if (state.kind === 'stereo' && state.rightSequence) {
      try {
        const right = await loadImage(index, 1);
        if (token !== frameToken) return;
        state.right?.setImage(right);
        const badge = $('#badge-r');
        if (badge) badge.textContent = `第 ${index} 帧`;
      } catch (e) {
        log('error', 'hicorr_io', `右相机第 ${index} 帧解码失败：${e}`);
        toast(`右相机第 ${index} 帧解码失败`, 'err');
        const badge = $('#badge-r');
        if (badge) badge.textContent = '解码失败';
      }
    }
    setStatusState('ok', '就绪');
  } catch (e) {
    log('error', 'hicorr_io', `第 ${index} 帧解码失败：${e}`);
    toast(`第 ${index} 帧解码失败`, 'err');
    setStatusState('err', '解码失败');
    return;
  }
  updateStatus();
  renderTimeline();
  // Not `renderTree`: the list is already built, and rebuilding it would drop
  // the scroll position the user is navigating by.
  markTree({ reveal: true });
  // The chart's selected bar follows the frame: the viewports are the picture,
  // the chart is the index into it.
  if (state.stage === 'calib') state.pose = index;
  // A batch has a result per frame; stepping is how you look at them.
  if (state.kind === 'stereo') {
    // The 3D half: the frame's own cloud, out of the stored batch. The 2D
    // result views have no meaning for a stereo run, and the timeline is the
    // way the user navigates the depth data.
    await showStereoFrame(index);
  } else {
    await showResultFor(index, token);
  }
}

/** Decode a frame once, however many callers ask for it at the same time. */
function loadImage(index, view = 0) {
  const sequence = view === 0 ? state.sequence : state.rightSequence;
  const camera = view === 0 ? '左' : '右';
  if (!sequence) return Promise.reject(new Error(`没有${camera}相机的序列`));
  const entry = sequence.frames[index];
  // Named rather than left to a `TypeError` three lines later: the caller's
  // catch reports "frame N failed to decode", and an index past the end is not
  // a decode failure -- it is two sequences of different lengths.
  if (!entry) {
    return Promise.reject(new Error(
      `${camera}相机没有第 ${index} 帧（共 ${sequence.frames.length} 帧）`));
  }
  const path = entry.path;
  const cached = state.images.get(path);
  if (cached) return Promise.resolve(cached);
  const pending = state.pending.get(path);
  if (pending) return pending;

  const promise = (async () => {
    // Two commands rather than one with a default: `frame_png` is the 2D path
    // and every existing caller means "the only camera there is".
    const frame = view === 0
      ? await invoke('frame_png', { index })
      : await invoke('view_png', { view, index });
    const img = new Image();
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = () => reject(new Error('浏览器拒绝解码这一帧的 PNG'));
      img.src = `data:image/png;base64,${frame.data}`;
    });
    state.images.set(path, img);
    // Two frames is enough to make stepping back and forth instant without
    // pinning tens of megabytes per visited frame.
    if (state.images.size > 2) {
      const oldest = state.images.keys().next().value;
      if (oldest !== path) state.images.delete(oldest);
    }
    return img;
  })().finally(() => state.pending.delete(path));

  state.pending.set(path, promise);
  return promise;
}

/* ============================ rendering: tree ============================ */

/** Rows appended per animation frame while a long sequence is being listed. */
const TREE_CHUNK = 240;

/**
 * Forget the frame rows, and the two highlights that pointed into them.
 *
 * Only the tree that is about to list frames calls this: the other tab may be
 * holding rows of its own, and clearing the table under it would silently stop
 * the current-frame highlight without anything looking wrong.
 */
function resetTreeRows() {
  state.treeRows.clear();
  state.treeSelected = null;
  state.treeRef = null;
}

/**
 * The 标定 tab: the target's images, and what the solver made of them.
 *
 * Calibration only. The specimen's frames, its runs and the project's sidecars
 * are the 散斑 tab's business -- a tree that mixes the two makes "which images
 * am I about to solve" a question about the specimen.
 */
function renderTree() {
  const box = $('#tree');
  // Bumped on every rebuild. The chunked listing below stops when it moves on,
  // so a rebuild during a listing cannot interleave two sequences' rows.
  const generation = ++state.treeGen;
  box.replaceChildren();
  // The frame list belongs to this tree only while the session holds the
  // target's poses; otherwise the 散斑 tab owns those rows.
  const ownsFrames = state.sequenceRole === 'calib' && !!state.sequence;
  if (ownsFrames) resetTreeRows();

  const poses = ownsFrames ? state.sequence : null;

  if (poses) {
    const { dir, frames } = poses;
    // The project's name when there is one: the folder is where the images
    // live, the project is what the user is working on.
    const name = state.project?.name ?? dir.split(/[\\/]/).filter(Boolean).pop() ?? dir;
    box.appendChild(el('div', null, `▾ ${esc(name)}`));

    // A branch, not a leaf: it opens to every pose. The first version listed
    // the first, the current and the last with the rest collapsed into "… N
    // 帧", which was a table of contents for a book with no pages.
    const seq = el('div', 'l2 branch',
      `${state.treeOpen ? '▾' : '▸'} 标定图像 (${fmtInt(frames.length)} 对)`);
    seq.onclick = () => { state.treeOpen = !state.treeOpen; renderTree(); };
    box.appendChild(seq);

    if (state.treeOpen) {
      // A holder of its own: the chunked listing appends to whatever parent it
      // was given, and handing it `box` would drop the later chunks *after* the
      // 标定结果 branch instead of under the images.
      const holder = el('div');
      box.appendChild(holder);
      listFrames(holder, generation);
    }
  }

  // 标定结果, one node per solved rig: the images it was solved from, its
  // intrinsics, its extrinsics, its residuals. A second solve -- different
  // flags, a re-run after improving the detector -- is a second node, and both
  // stay; the tree is the history the user reasons from.
  const calib = el('div', 'l2 branch',
    `${state.calibOpen ? '▾' : '▸'} 标定结果 (${fmtInt(state.calibs.length)})`);
  calib.onclick = () => { state.calibOpen = !state.calibOpen; renderTree(); };
  box.appendChild(calib);
  if (state.calibOpen) {
    if (!state.calibs.length) {
      box.appendChild(el('div', 'l3',
        '还没有标定结果。工具栏「标定图像」选一个成对的标定图像文件夹，再点「求解」。'));
    }
    for (const c of state.calibs) box.appendChild(calibNode(c));
  }

  if (!poses && !state.calibs.length) {
    box.appendChild(el('div', 'empty',
      '<b>还没有标定</b><br>工具栏「标定图像」选一个文件名以 _0 / _1 结尾的文件夹，' +
      '载入后在两个视口里核对配对，再点「求解」。'));
  }
}

/**
 * One calibration's subtree.
 *
 * The numbers come from the backend's report for that rig (`ensureCalibDetail`
 * fetches them once, on first expansion), never from a second copy the front
 * end might drift away from. A pose row jumps the viewports to that pose; an
 * RMS row jumps to the pose it belongs to -- the tree is how the user gets
 * from "which pose is bad" to "that pose, on screen".
 */
function calibNode(c) {
  const n = c.nodes;
  const frag = document.createDocumentFragment();
  const open = n.open;
  const s = c.summary;
  const active = state.activeCalib === c.id;
  const head = el('div', `l2 node${active ? ' sel' : ''}`,
    `<span class="nm">${open ? '▾' : '▸'} 标定 #${c.id + 1} · ${fmtInt(s.used)} 位姿</span>` +
    `<span class="n">rms ${fmtNum(s.rms, 3)}</span>`);
  head.title = `${c.dir}\n${s.used} 位姿（${s.failed} 剔除）· rms ${fmtNum(s.rms, 3)} px · ` +
    `极线最差 ${fmtNum(s.worst_epipolar, 3)} px · 基线 ${fmtNum(s.baseline, 2)} mm\n` +
    '点击：切换到这份标定并在视口打开它的图像';
  head.onclick = () => activateCalib(c.id);
  frag.appendChild(head);
  if (!open) return frag;

  const seq = el('div', 'l3 branch',
    `${n.seqOpen ? '▾' : '▸'} 标定图像序列 (${fmtInt(s.used)} 位姿)`);
  seq.onclick = () => {
    n.seqOpen = !n.seqOpen;
    if (n.seqOpen && state.activeCalib !== c.id) {
      // The pose rows read the session, so looking at them means looking at
      // this rig's folder; activating is the click's other half.
      activateCalib(c.id);
    }
    renderTree();
  };
  frag.appendChild(seq);
  if (n.seqOpen && state.activeCalib === c.id && state.sequenceRole === 'calib' && state.sequence) {
    // Pose rows are the session's frames -- `frameRow` registers them in the
    // same table `markTree` reads, so the current pose highlights itself.
    // Built synchronously: a calibration has tens of poses, not thousands,
    // and a fragment already handed to the document cannot be appended into
    // later (the rAF chunking the frame list uses needs a live parent).
    state.sequence.frames.forEach((frame, i) => frag.appendChild(frameRow(i)));
    markTree();
  }

  const intr = el('div', 'l3 branch',
    `${n.intrOpen ? '▾' : '▸'} 内参`);
  intr.onclick = async () => {
    n.intrOpen = !n.intrOpen;
    if (n.intrOpen) await ensureCalibDetail(c);
    renderTree();
  };
  frag.appendChild(intr);
  if (n.intrOpen && c.detail) {
    // Two answers per camera, and they are different questions: the mono row is
    // what that lens measures on its own frames, the pair's intrinsics are what
    // the stereo refinement settled on. A camera that is soft shows up in the
    // first and hides in the second.
    c.detail.cameras.forEach((cam, i) => {
      const row = el('div', 'l3 node',
        `<span class="nm">相机 ${i + 1}</span>` +
        `<span class="n">fx ${fmtNum(cam.fx, 1)} · fy ${fmtNum(cam.fy, 1)}</span>`);
      const mono = c.detail.mono?.[i];
      row.title = `相机 ${i + 1}：fx ${fmtNum(cam.fx, 2)} · fy ${fmtNum(cam.fy, 2)} · ` +
        `cx ${fmtNum(cam.cx, 2)} · cy ${fmtNum(cam.cy, 2)} · fs ${fmtNum(cam.fs, 4)}\n` +
        `k1 ${fmtNum(cam.k1, 5)} · k2 ${fmtNum(cam.k2, 5)} · k3 ${fmtNum(cam.k3, 5)}\n` +
        `p1 ${fmtNum(cam.p1, 5)} · p2 ${fmtNum(cam.p2, 5)}` +
        (mono
          ? `\n单目标定：rms ${fmtNum(mono.rms, 3)} px · ` +
            `fx ${fmtNum(mono.intrinsics.fx, 2)} · fy ${fmtNum(mono.intrinsics.fy, 2)} · ` +
            `cx ${fmtNum(mono.intrinsics.cx, 2)} · cy ${fmtNum(mono.intrinsics.cy, 2)}`
          : '\n单目标定：这份标定是从文件读入的，没有记录单目结果');
      frag.appendChild(row);
    });
  }

  const ext = el('div', 'l3 branch',
    `${n.extOpen ? '▾' : '▸'} 外参`);
  ext.onclick = async () => {
    n.extOpen = !n.extOpen;
    if (n.extOpen) await ensureCalibDetail(c);
    renderTree();
  };
  frag.appendChild(ext);
  if (n.extOpen && c.detail) {
    const { r, t, baseline } = c.detail.extrinsics;
    const row = (text) => {
      const div = el('div', 'l3', text);
      div.style.whiteSpace = 'pre';
      div.style.overflowX = 'auto';
      return div;
    };
    frag.appendChild(row(
      `基线 ${fmtNum(baseline, 3)} mm\n` +
      `t = [${t.map((v) => fmtNum(v, 3)).join(', ')}] mm\n` +
      `R = [${r.slice(0, 3).map((v) => fmtNum(v, 4)).join(' ')}]\n` +
      `    [${r.slice(3, 6).map((v) => fmtNum(v, 4)).join(' ')}]\n` +
      `    [${r.slice(6, 9).map((v) => fmtNum(v, 4)).join(' ')}]`));
  }

  const rms = el('div', 'l3 branch',
    `${n.rmsOpen ? '▾' : '▸'} RMS · 总体 ${fmtNum(s.rms, 3)} px`);
  rms.onclick = async () => {
    n.rmsOpen = !n.rmsOpen;
    if (n.rmsOpen) await ensureCalibDetail(c);
    renderTree();
  };
  frag.appendChild(rms);
  if (n.rmsOpen && c.detail) {
    const mono = c.detail.mono;
    frag.appendChild(el('div', 'l3',
      `极线最差 ${fmtNum(s.worst_epipolar, 3)} px · 剔除 ${fmtInt(s.failed)}`));
    if (mono) {
      frag.appendChild(el('div', 'l3',
        `单目 rms · 相机 1 ${fmtNum(mono[0].rms, 3)} px · 相机 2 ${fmtNum(mono[1].rms, 3)} px`));
    }
    let rank = 0;
    for (const p of c.detail.poses) {
      // `per_view` is one entry per pose that reached the solve, in this order.
      const at = p.used ? rank : -1;
      if (p.used) rank += 1;
      const left = at >= 0 ? mono?.[0]?.per_view?.[at] : null;
      const right = at >= 0 ? mono?.[1]?.per_view?.[at] : null;
      const row = el('div', 'l3 node',
        `<span class="nm">${esc(p.stem)}</span>` +
        `<span class="n">${p.used
          ? (mono ? `左 ${fmtNum(left, 3)} · 右 ${fmtNum(right, 3)}` : fmtNum(p.rms, 3) + ' px')
          : '剔除'}</span>` +
        (p.stem === c.detail.chosen_stem ? '<span class="n tag">最终外参</span>' : ''));
      row.title = p.used
        ? `${p.stem}：该帧单独求外参的重投影 rms ${fmtNum(p.rms, 3)} px` +
          (mono ? `\n单目：相机 1 ${fmtNum(left, 3)} px · 相机 2 ${fmtNum(right, 3)} px` : '') +
          (p.stem === c.detail.chosen_stem ? '\n这一对的外参就是最终结果' : '') +
          '\n点击在视口打开'
        : `${p.stem}：${p.reason ?? '因误差过大被剔除'}`;
      row.onclick = async () => {
        await activateCalib(c.id);
        const index = poseIndex(p.stem);
        if (index >= 0) await showFrame(index);
        else toast(`找不到位姿 ${p.stem}`, 'err');
      };
      frag.appendChild(row);
    }
  }
  return frag;
}

/** Which session frame a pose stem corresponds to. */
function poseIndex(stem) {
  const frames = state.sequence?.frames ?? [];
  return frames.findIndex((f) => f.name.startsWith(stem));
}

/**
 * Whether two folder strings name the same directory.
 *
 * The window holds one spelling from a native picker and another from the
 * backend, and on Windows they differ in separators and case. A byte comparison
 * says "different folder" for the same folder, which silently stops the
 * detections from being drawn.
 */
function sameDir(a, b) {
  if (!a || !b) return false;
  const norm = (p) => String(p).replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase();
  return norm(a) === norm(b);
}

/**
 * One pose's single-camera residuals, or null when the report has none.
 *
 * `mono.per_view` holds one entry per pose that reached the solve, so the pose's
 * position in that list is the number of used poses before it -- not the pose
 * index, which also counts the rejected ones.
 */
function monoForPose(detail, index) {
  const mono = detail?.mono;
  const pose = detail?.poses?.[index];
  if (!mono || !pose?.used) return null;
  let rank = 0;
  for (let i = 0; i < index; i += 1) if (detail.poses[i].used) rank += 1;
  return [mono[0].per_view?.[rank] ?? null, mono[1].per_view?.[rank] ?? null];
}

/** The rig's per-pose numbers, fetched once and kept on the node. */
async function ensureCalibDetail(c) {
  if (c.detail || !TAURI) return;
  // One fetch site: `refreshCalibReport` also installs the report behind the
  // result views, so the tree and the charts cannot disagree.
  await refreshCalibReport(c.id);
}

/**
 * Point the session at one of the solved calibrations.
 *
 * Selecting is not re-solving: the rig is in memory, so this names it to the
 * backend, opens its folder if the viewports are showing something else, and
 * puts the result views back on the calibration stage.
 */
async function activateCalib(id) {
  const c = state.calibs.find((x) => x.id === id);
  if (!c || !TAURI) return;
  let solved;
  try {
    solved = await invoke('stereo_select', { rig: id });
  } catch (e) {
    toast(String(e), 'err');
    return;
  }
  state.stereo = solved.summary;
  state.activeCalib = id;
  // 求解 re-runs *this* folder: selecting a rig is also how a user gets back to
  // "solve these poses again after I changed the board", and asking for the
  // folder a second time is the one thing that would make that awkward.
  state.pendingCalib = { layout: c.second ? 'split' : 'paired', first: c.dir, second: c.second, flags: {} };
  if (state.sequence?.dir !== c.dir) {
    try {
      const infos = await invoke('open_stereo', {
        first: c.dir,
        second: c.second ?? null,
      });
      if (!requireStereo('标定图像')) return;
      state.rightSequence = infos[1] ?? null;
      // The poses, not a specimen: `speckle: false` keeps them out of the 散斑
      // tree and puts the frame list under the 标定 tab where they belong.
      await adoptSequence(infos[0], { speckle: false });
    } catch (e) {
      log('warn', 'hicorr_stereo', `标定图像没能载入视口：${e}`);
    }
  }
  renderTree();
  setWorkflow('calib');
  setStage('calib');
  await refreshCalibReport(id);
  await loadOverlay(state.frame);
  selectResultTab('rcalib');
}

/**
 * Remember a solved calibration for the tree.
 *
 * `dir` is recovered from the summary's file path (the file sits in the pose
 * folder) so a rig read back from a project lands in the tree the same way a
 * freshly solved one does. The branch opens on the first solve: a tree that
 * stays collapsed after the user just did the thing is a tree they think
 * broke.
 */
function registerCalib({ id, summary, dir, second }) {
  const known = state.calibs.find((x) => x.id === id);
  // A solve makes its rig the one in force -- the backend's `stereo_calibrate`
  // sets `side.active` to it. Mirroring that here is what lets the viewports
  // know which folder's detections they may draw: without it `activeCalib`
  // stays null after a fresh solve, the "is this the rig's own folder" test
  // fails, and every frame after the one the solve explicitly loaded is drawn
  // bare.
  state.activeCalib = id;
  if (known) {
    known.summary = summary;
    known.detail = null;
    return known;
  }
  const c = {
    id,
    summary,
    dir: dir ?? String(summary.path ?? '').replace(/[\\/][^\\/]*$/, ''),
    second: second ?? null,
    detail: null,
    nodes: { open: true, seqOpen: false, intrOpen: false, extOpen: false, rmsOpen: false },
  };
  state.calibs.push(c);
  state.calibOpen = true;
  return c;
}

/**
 * Append one row per frame, a few hundred per animation frame.
 *
 * All of them, eventually: 600 rows of text is nothing for the DOM, but
 * building them in one synchronous pass is a visible stall on a cold window.
 * Chunking keeps the first screenful instant and costs one closure. Full
 * virtualisation would be the answer for tens of thousands of frames, and it
 * would also mean recycling rows, tracking scroll offsets and losing the
 * scroll-into-view that makes arrow-key stepping readable -- not a trade worth
 * making at this scale.
 */
function listFrames(box, generation, current = () => state.treeGen) {
  const { frames } = state.sequence;
  let i = 0;
  const step = () => {
    // The caller's own generation counter: the two trees rebuild on different
    // events, and a listing started by one must not be cancelled -- or kept
    // alive -- by the other's counter.
    if (generation !== current()) return;
    const end = Math.min(frames.length, i + TREE_CHUNK);
    const frag = document.createDocumentFragment();
    for (; i < end; i += 1) frag.appendChild(frameRow(i));
    box.appendChild(frag);
    markTree();
    if (i < frames.length) requestAnimationFrame(step);
  };
  step();
}

function frameRow(i) {
  const frame = state.sequence.frames[i];
  const row = el('div', 'l3 node',
    `<span class="nm">${esc(frame.name)}</span>` +
    `<span class="n">#${i}</span>` +
    '<span class="n tag">参考</span>');
  row.title = `${frame.name} · 序列第 ${i} 帧`;
  row.onclick = () => showFrame(i);
  state.treeRows.set(i, row);
  return row;
}

/**
 * Move the two highlights without rebuilding the list.
 *
 * `showFrame` used to call `renderTree`, which was cheap when the tree held
 * three rows and is not when it holds six hundred: every arrow-key step would
 * rebuild the list and throw the scroll position back to the top, so stepping
 * past row 20 would scroll the frame you just left out of sight.
 */
function markTree({ reveal = false } = {}) {
  const sel = state.treeRows.get(state.frame) ?? null;
  if (sel !== state.treeSelected) {
    state.treeSelected?.classList.remove('sel');
    sel?.classList.add('sel');
    state.treeSelected = sel;
  }
  const ref = state.treeRows.get(state.reference) ?? null;
  if (ref !== state.treeRef) {
    state.treeRef?.classList.remove('ref');
    ref?.classList.add('ref');
    state.treeRef = ref;
  }
  // `nearest` scrolls only when the row is actually out of view, so a user who
  // scrolled the tree by hand is not yanked back on every frame step.
  if (reveal) sel?.scrollIntoView({ block: 'nearest' });
}

/* ============================ rendering: parameters ============================ */

/**
 * Chinese labels for the names the solver puts on the wire.
 *
 * Keyed by the enum, not by the value: `none` is a legitimate `InitialGuess`
 * *and* a legitimate `Refinement`, and the two mean different things. Keying by
 * value alone would label one of them wrong, and there is no way to notice from
 * the label.
 *
 * These are the front end's, because they are Chinese and `hicorr` has no `t()`.
 * What comes from Rust is the name; if `plan_options` grows a variant this table
 * has not heard of, the dropdown shows the raw spelling rather than dropping the
 * option -- and `every_option_name_has_a_label` fails the build.
 */
const OPTION_LABELS = {
  // `none` has no label because it is not offered: it means "keep whatever the
  // caller put in the POI", and this program never seeds POIs -- it would mean
  // starting every subset from zero, which is not a choice, it is a broken run.
  initial_guess: { fftcc: 'FFT-CC', feature: 'SIFT' },
  // Both are cubic; the difference is how the control net is obtained. Naming
  // the order is the useful half -- "exact" told the user nothing they could act
  // on.
  interpolant: {
    bspline: '三次 B 样条（全局）',
    'local-bspline': '三次 B 样条（局部 4×4）',
    // The accuracy setting: twice the stencil, and it needs the quintic's own
    // gradient map, so it costs a second prefilter of the reference.
    quintic: '五次 B 样条（高精度）',
  },
  subset_shape: {
    rect: '方形（整个包围盒）',
    circle: '圆形（去掉四角）',
    gaussian: '高斯加权',
  },
  strain_mode: {
    'local-fit': '邻域拟合（低噪声）',
    'shape-gradient': '形函数梯度（高分辨率）',
  },
  refinement: {
    icgn1: 'IC-GN 一阶', icgn2: 'IC-GN 二阶',
    iclm1: 'IC-LM 一阶', iclm2: 'IC-LM 二阶',
    // Marked because it is the only refinement whose answer depends on the
    // path taken from a seed, and whose errors are correlated rather than
    // independent. An operator choosing it for a strain field should know.
    nr1: 'NR 一阶（慢）', rgdic1: 'RG-DIC（路径相关）', none: '不细化',
  },
  strain_description: { lagrangian: '拉格朗日', eulerian: '欧拉' },
  strain_approximation: { cauchy: '柯西（小应变）', green: '格林（有限应变）' },
  // D-053's two dropdowns are the front end's own vocabulary -- they do not
  // cross into Rust, so they live here and nowhere else.
  ref_source: { first: '序列首帧', index: '指定帧', current: '当前帧' },
  ref_update: { never: '不更新', every5: '每 5 帧', every10: '每 10 帧', every20: '每 20 帧' },
};

/** The label for a value of a named enum, or the raw name when unknown. */
function enumLabel(table, value) {
  if (value == null) return '—';
  return optionLabel(table, String(value));
}

/**
 * Read the plan and the ROI the next run will use.
 *
 * There is no parameter panel any more: the parameters live in the run dialog,
 * which is where they are actually decided. What is left here is the state the
 * rest of the page needs -- the radius inputs in the toolbar, the ROI summary
 * in the status bar, and the lattice the subset-window overlay draws.
 */
async function syncPlanState() {
  if (!TAURI) return;
  try {
    state.plan = await invoke('plan_current');
  } catch (e) {
    log('error', 'studio::calc', `读取计算参数失败：${e}`);
    return;
  }
  if (!state.plan || typeof state.plan !== 'object') return;

  // Read the ROI from the backend rather than trusting the local copy. Two
  // copies of one fact drift, and the copy that drifts is always the one the
  // run uses.
  state.roi = await invoke('roi_current').catch(() => state.roi);

  writeRadius(state.plan.subset_radius);
  await refreshGrid();
  writeStep(state.grid?.step ?? state.plan.subset_radius?.[0]);
  refreshToolbar();
  // Redrawn here, not by the caller: this is where `state.roi` and `state.grid`
  // change, and a viewport that keeps the old region on screen while the status
  // bar reports the new one is the worst of both.
  state.left?.draw();
  updateStatus();
}

/** The ROI as one line for a 220px status bar. */
function roiSummary() {
  const parts = state.roi?.parts ?? [];
  if (!parts.length) return '全图';
  const first = parts[0].shape;
  let text;
  if (first.kind === 'polygon') {
    text = `${first.points.length} 点`;
  } else {
    const box = boxOf(first);
    text = `${first.kind === 'ellipse' ? '椭圆' : '矩形'} ` +
      `${Math.round(box.x1 - box.x0)}×${Math.round(box.y1 - box.y0)}`;
  }
  if (parts[0].inverted) text += ' · 反选';
  if (parts.length > 1) {
    const holes = parts.slice(1).filter((p) => p.inverted).length;
    text += ` · 组合 ${parts.length - 1}`;
    if (holes) text += `（挖除 ${holes}）`;
  }
  return text;
}

/* ============================ rendering: timeline ============================ */

function renderTimeline() {
  const zncc = $('#zncc');
  zncc.replaceChildren();

  if (!state.sequence) {
    $('#tl-first').textContent = '帧 —';
    $('#tl-last').textContent = '帧 —';
    $('#tl-now').textContent = '未加载';
    $('#tl-fill').style.width = '0%';
    $('#tl-head').style.left = '0%';
    $('#tl-head').hidden = true;
    $('.tl .track').classList.add('empty-track');
    return;
  }

  const count = state.sequence.frames.length;
  const at = count > 1 ? state.frame / (count - 1) : 0;
  $('.tl .track').classList.remove('empty-track');
  $('#tl-first').textContent = `帧 0 · ${state.sequence.frames[0].name}`;
  $('#tl-last').textContent = `帧 ${count - 1}`;
  $('#tl-now').textContent = `帧 ${state.frame} · ${Math.round(at * 100)}%`;
  $('#tl-fill').style.width = `${at * 100}%`;
  $('#tl-head').hidden = false;
  $('#tl-head').style.left = `${at * 100}%`;

  // One bar per frame of the last batch. Scaling to the batch's own range is
  // what makes a run that is uniformly good still readable: ZNCC lives between
  // 0.9 and 1.0 in practice, so a 0..1 axis would draw a flat wall of full bars.
  // The stereo batch reports the same stat shape ("valid" = reconstructed
  // points), so one renderer draws both.
  const stats = (state.kind === 'stereo'
    ? state.stereoBatch?.stats
    : state.batch?.stats) ?? [];
  if (!stats.length) {
    zncc.appendChild(el('div', 'empty',
      state.kind === 'stereo' ? '运行 3D 计算后，这里显示每帧的重建点数。' : '运行计算后，这里显示每帧的平均 ZNCC。'));
    return;
  }
  // What a bar means depends on the pipeline behind it. A 2D run's per-frame
  // figure is its mean ZNCC. A 3D run's is its reconstructed *fraction*: the
  // health metric of the sequence is the epipolar residual, but a residual is
  // "lower is better" and a bar chart of it would read upside down. The fraction
  // is monotone in the right direction, it is what the operator actually
  // watches, and it is what this strip's own empty state has always promised.
  const stereo = state.kind === 'stereo';
  const metric = stereo
    ? (s) => (s.pois ? s.valid / s.pois : 0)
    : (s) => s.mean_zncc;
  const values = stats.map(metric).filter((v) => Number.isFinite(v));
  const lo = values.length ? Math.min(...values) : 0;
  const hi = values.length ? Math.max(...values) : 1;
  const span = hi - lo;

  stats.forEach((stat) => {
    const bar = el('i');
    const value = metric(stat);
    const t = span > 1e-6 && Number.isFinite(value) ? (value - lo) / span : 1;
    bar.style.height = `${12 + t * 88}%`;
    if (stat.valid === 0) bar.classList.add('bad');
    if (stat.target === state.frame) bar.classList.add('cur');
    bar.title = `第 ${stat.target} 帧 · 重建 ${fmtInt(stat.valid)}/${fmtInt(stat.pois)}` +
      (stereo
        ? ` · 极线残差 ${fmtNum(stat.epipolar_rms, 3)} px` +
          (stat.outliers ? ` · 剔除 ${fmtInt(stat.outliers)}` : '') +
          ` · 参考第 ${stat.reference_frame} 帧`
        : ` · 平均 ZNCC ${fmtNum(stat.mean_zncc, 4)}`) +
      ` · ${fmtNum(stat.total_ms, 0)} ms`;
    bar.onclick = () => showFrame(stat.target);
    zncc.appendChild(bar);
  });
}

/** The 进度 tab: the batch in flight, or what the last one did. */
function renderProgressPane() {
  const box = $('#progress');
  if (!box) return;
  const p = state.runProgress;
  if (!p) {
    box.innerHTML = state.kind === 'stereo'
      ? (state.stereoBatch
        ? `<div class="empty">上一次 3D 计算：${fmtInt(state.stereoBatch.stats.length)} 帧` +
          `${state.stereoBatch.cancelled ? '（已停止）' : ''} · ` +
          `${fmtNum(state.stereoBatch.total_ms, 0)} ms。结果在「3D 点云」与「时间轴」里。</div>`
        : '<div class="empty">当前没有后台任务。</div>')
      : (state.batch
        ? `<div class="empty">上一次计算：${fmtInt(state.batch.stats.length)} 帧` +
          `${state.batch.cancelled ? '（已停止）' : ''} · ` +
          `${fmtNum(state.batch.total_ms, 0)} ms。结果在「结果表」与「时间轴」里。</div>`
        : '<div class="empty">当前没有后台任务。</div>');
    return;
  }
  const pct = p.total > 0 ? Math.round((p.done / p.total) * 100) : 0;
  box.replaceChildren();
  const bar = el('div', 'runbar');
  const fill = el('i');
  fill.style.width = `${pct}%`;
  bar.appendChild(fill);
  box.appendChild(bar);
  box.appendChild(el('div', 'runlabel',
    state.kind === 'stereo'
      ? `第 ${fmtInt(p.frame)} 帧 · ${fmtInt(p.done)}/${fmtInt(p.total)} · ${pct}% · ` +
        `重建 ${fmtInt(p.reconstructed ?? 0)}/${fmtInt(p.points ?? 0)} 点`
      : `第 ${fmtInt(p.frame)} 帧 · ${fmtInt(p.done)}/${fmtInt(p.total)} · ${pct}% · ` +
        `有效 ${fmtInt(p.valid)}/${fmtInt(p.pois)} · 平均 ZNCC ${fmtNum(p.mean_zncc, 4)}`));
}

/* ============================ the run ============================ */

/** Variables the 2D pipeline produces, in the order the picker lists them. */
/**
 * Below this, a displacement is not a measurement.
 *
 * The same numbers the backend uses to decide a map is one flat colour
 * (`run::flat_span`). They are here as well because the vector view scales
 * arrows to the field's own maximum: with no floor, the ~1e-5 px of refinement
 * noise in a reference frame correlated against itself gets multiplied by
 * 10 000 and drawn as a field of random arrows -- a picture of structure that
 * does not exist.
 */
const FLAT = { u: 1e-3, v: 1e-3, exx: 1e-6, eyy: 1e-6, exy: 1e-6, zncc: 1e-4 };

/** The three variables that only exist when the plan computes strain. */
const STRAIN_KEYS = new Set(['exx', 'eyy', 'exy']);

const VARIABLES = [
  ['u', 'u 位移 (px)'],
  ['v', 'v 位移 (px)'],
  // The length of the displacement vector. Offered next to its components
  // because the question "how far did this move" is not answered by either of
  // them alone, and reading it off two maps is arithmetic the program can do.
  ['magnitude', '总位移 |d| (px)'],
  ['exx', 'εxx'],
  ['eyy', 'εyy'],
  ['exy', 'εxy'],
  ['zncc', 'ZNCC'],
];

/**
 * The variables a stereo run produces. Displacements are millimetres here --
 * they come from the reconstructed 3D positions, not from image-plane
 * correlations -- and strain is not computed yet: the lattice is a 2D grid on
 * an unknown surface, and ε needs a decision about the surface's own frame
 * before a number would mean anything.
 */
/** The variable table in force for the current work mode.
 *
 * A stereo session's list *is* `CLOUD_VARIABLES`: the cloud, the 2D map and the
 * label all have to name the same six quantities, and a second three-entry list
 * here is how the legend came to offer u/v/w while the header offered six.
 */
function variablesFor() {
  return state.kind === 'stereo' ? CLOUD_VARIABLES : VARIABLES;
}

/**
 * Re-colour the last run without re-running it.
 *
 * `token` guards against a slower request for an earlier frame landing after a
 * faster one for the current frame. Without it the map, the legend and the
 * viewport's header could all describe frame 3 while the table described frame
 * 1 -- two frames of one batch, with different displacements, on screen at the
 * same time.
 */
async function refreshMap(token = frameToken) {
  // A stereo session has no 2D batch: its field lives in the 3D batch, one
  // entry per camera, and the map is drawn in that camera's own pixels. The
  // two paths share everything below the invoke -- the decode, the guard, the
  // legend -- because they produce the same thing.
  const stereo = state.kind === 'stereo';
  const target = stereo ? state.frame : state.result?.target;
  if (target == null) return;
  const variable = state.variable;
  try {
    const map = stereo
      ? await invoke('stereo_map_png', { variable, index: target, view: state.mapView })
      : await invoke('map_png', { variable, index: target });
    const img = new Image();
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = () => reject(new Error('浏览器拒绝解码云图'));
      img.src = `data:image/png;base64,${map.data}`;
    });
    if (token !== frameToken) return;
    state.mapImage = img;
    state.mapInfo = map;
  } catch (e) {
    if (token !== frameToken) return;
    log('error', 'hicorr_io', `云图生成失败：${e}`);
    state.mapImage = null;
    state.mapInfo = null;
  }
  renderLegend();
  updateResultOverlay();
}

/* ============================ the batch ============================ */

/**
 * Show the result of one frame, or nothing when that frame has none.
 *
 * A batch keeps every frame's POIs in the backend and hands them out one frame
 * at a time: 600 frames of 690 POIs is 414 000 rows, which is not something to
 * send across the IPC boundary so that one of them can be on screen.
 */
async function showResultFor(index, token = frameToken) {
  const stat = state.batch?.stats.find((s) => s.target === index);
  if (!stat) {
    if (token !== frameToken) return;
    state.result = null;
    state.poiIndex = null;
    state.selectedPoi = null;
    renderResults();
    renderLegend();
    updateResultOverlay();
    state.resultVp?.draw();
    updateStatus();
    return;
  }
  let summary = null;
  try {
    summary = await invoke('frame_result', { index });
  } catch (e) {
    log('error', 'hicorr', `读取第 ${index} 帧结果失败：${e}`);
  }
  // Same guard as `showFrame`: the table, the map and the status bar are three
  // writers, and they must all be writing about the same frame.
  if (token !== frameToken) return;
  state.result = summary;
  state.poiIndex = indexPois(summary);
  state.selectedPoi = null;
  renderResults();
  await refreshMap(token);
  if (token !== frameToken) return;
  state.resultVp?.draw();
  updateStatus();
}

/** One unlisten function per event the run dialog is watching. */
let stopRunListener = null;

/**
 * Watch a batch.
 *
 * Events rather than polling: a poll is a timer that keeps firing after the
 * window is gone, and `request_repaint` does not exist outside egui. Tauri's
 * `emit` is the one mechanism that wakes the page exactly when something
 * happens.
 */
async function listenRun(api) {
  const offs = [];
  const { listen } = TAURI.event;

  offs.push(await listen('hicorr://run/progress', (event) => {
    const p = event.payload;
    state.runProgress = p;
    api.progress(p.done, p.total,
      `第 ${p.frame} 帧 · 有效 ${fmtInt(p.valid)}/${fmtInt(p.pois)} · ` +
      `平均 ZNCC ${fmtNum(p.mean_zncc, 4)} · ${fmtNum(p.elapsed_ms, 0)} ms`);
    renderProgressPane();
    updateStatus();
  }));

  offs.push(await listen('hicorr://run/done', (event) => {
    finishRun(event.payload, api);
  }));

  offs.push(await listen('hicorr://run/error', (event) => {
    const message = String(event.payload);
    state.running = false;
    api.busy(false);
    api.status(message, true);
    state.runProgress = null;
    renderProgressPane();
    log('error', 'hicorr', `计算失败：${message}`);
    toast(message, 'err');
    setStatusState('err', '计算失败');
    updateStatus();
  }));

  offs.push(await listen('hicorr://stereo/progress', (event) => {
    onStereoProgress(event.payload);
  }));

  offs.push(await listen('hicorr://stereo/done', (event) => {
    onStereoDone(event.payload);
  }));

  return () => offs.forEach((off) => off());
}

async function finishRun(report, api) {
  stopRunListener?.();
  stopRunListener = null;
  state.running = false;
  state.batch = report;
  state.runProgress = null;
  api?.busy(false);
  adoptRun(report);
  renderProgressPane();
  renderTimeline();

  const n = report.stats.length;
  if (report.cancelled) {
    log('warn', 'hicorr', `计算已停止：完成 ${n} 帧，共 ${fmtNum(report.total_ms, 0)} ms`);
  } else {
    log('info', 'hicorr', `计算完成：${n} 帧 · ${fmtNum(report.total_ms, 0)} ms`);
  }
  if (report.save_error) {
    // The numbers are in memory and on screen; only the copy on disk failed.
    log('warn', 'hicorr_io', `结果没能存进项目：${report.save_error}`);
  } else if (report.saved) {
    log('info', 'hicorr_io', `结果已存入项目：${report.saved}`);
  }

  const failed = report.stats.filter((s) => s.valid === 0).length;
  if (failed > 0) {
    log('warn', 'hicorr', `${failed} 帧没有一个 POI 达到有效 ZNCC 阈值。`);
  }

  // Land on the last frame that measured something, not on whatever frame the
  // timeline happened to be showing.
  //
  // This used to keep `state.frame`, which after opening a sequence is 0 -- and
  // frame 0 is the reference, whose displacement is identically zero. The run
  // finished, the table filled with zeros and the map came out one flat colour,
  // which reads exactly like "nothing was computed". Measured on a two-frame
  // test: frame 0 spans 2e-5 mm and frame 1 spans 3 mm.
  const measured = report.stats.filter((s) => s.valid > 0);
  const land = measured.length ? measured[measured.length - 1].target : report.stats[0]?.target;
  if (land != null) await showFrame(land);
  api?.close();
  activateTab('bottom', 'bt4');
  setStatusState('ok', '就绪');
  updateStatus();
}

/** Start a batch from the dialog, and keep the dialog open to show progress. */
async function startBatch(draft, api) {
  const end = Math.round(draft.endFrame);
  const reference = state.reference;
  if (reference > end) {
    throw `参考帧 ${reference} 在结束帧 ${end} 之后：0…${end} 里没有参考帧`;
  }

  // Which pipeline runs is a property of the session, not of the button. A
  // stereo project and a mono project open the same settings dialog and press
  // the same 开始计算, and until this branch existed the stereo one silently ran
  // the 2D correlator on camera 0 -- a project with two cameras and a
  // calibration produced a u/v table and an empty 3D view, with no error
  // anywhere to say so.
  if (state.kind === 'stereo') {
    return startStereoBatch(reference, end, api);
  }

  // The old batch belongs to the old plan. Keeping it would leave a map on
  // screen that the next run would not produce.
  resetResult();
  state.batch = null;
  renderTimeline();

  state.running = true;
  state.runApi = api;
  api.busy(true);
  api.progress(0, end + 1, '正在准备…');
  log('info', 'hicorr', `开始计算：参考帧 ${reference} · 第 0…${end} 帧（共 ${end + 1} 帧）`);
  setStatusState('busy', '计算中');

  stopRunListener?.();
  stopRunListener = await listenRun(api);

  try {
    await invoke('run_sequence', { reference, end });
  } catch (e) {
    stopRunListener?.();
    stopRunListener = null;
    state.running = false;
    api.busy(false);
    setStatusState('err', '计算失败');
    throw e;
  }
  // `false` keeps the dialog open: the run is only just started.
  return false;
}

/**
 * Run the 3D batch: the same loop, three matches per point and a reconstruction
 * per frame.
 *
 * Split out of `stereoRun` so the settings dialog and the 计算 menu entry take
 * the same path -- two entry points to one measurement is how the two drift
 * apart.
 */
async function startStereoBatch(reference, end, api) {
  if (!TAURI) { notWired('3D 计算'); return false; }
  if (!state.stereo) {
    try { state.stereo = (await invoke('stereo_status'))?.summary ?? null; } catch (e) { state.stereo = null; }
  }
  if (!state.stereo) {
    throw '还没有标定：标定 → 求解标定…';
  }
  if (!state.sequence) {
    throw '先打开散斑序列（工具栏「散斑」）';
  }
  if (!state.rightSequence) {
    throw '只加载了一台相机：3D 计算要两台（文件 → 导入图像对）';
  }
  if (state.running) {
    throw '上一次计算还在跑，等它结束或先停止';
  }
  const total = state.sequence.frames.length;
  if (end >= total) {
    throw `结束帧 ${end} 不在序列里（共 ${total} 帧）`;
  }

  resetResult();
  state.stereoBatch = null;
  state.cloud = null;
  state.cloudBounds = null;
  state.cloudVariable = state.cloudVariable ?? 'magnitude';
  // Yaw and pitch chosen so a flat specimen reads as a plate rather than a line:
  // looking straight down is the plan view the old renderer drew, and looking
  // edge-on collapses the depth it was supposed to show.
  state.cloudView = state.cloudView ?? { yaw: -0.45, pitch: 0.75, zoom: 1 };
  renderTimeline();

  state.running = true;
  state.runApi = api;
  api.busy(true);
  api.progress(0, end + 1, '正在准备…');
  log('info', 'hicorr_stereo', `3D 序列计算：参考 ${reference} · 第 0…${end} 帧`);
  setStatusState('busy', '3D 计算中');

  stopRunListener?.();
  stopRunListener = await listenRun(api);

  try {
    // The toolbar's radii and step, not a second set of fields: they are the
    // same physical thing in a 2D run and a 3D one, and two places to set them
    // is two places to disagree.
    await invoke('stereo_run_sequence', {
      reference,
      end,
      subset: state.plan?.subset_radius?.[0] ?? null,
      step: state.grid?.step ?? null,
      distance: null,
      // Three behaviours from two fields: SIFT only, FFT-CC only, or FFT-CC with
      // a SIFT retry. `auto` is a policy, not a guess, so it is not a value of
      // `initial_guess` -- the backend takes it as the run's policy and the plan
      // keeps the two real choices.
      guess:
        state.plan?.initial_guess === 'feature'
          ? 'sift'
          : state.plan?.auto_guess === false
            ? 'fftcc'
            : 'auto',
      auto_guess: state.plan?.auto_guess ?? true,
      // The only geometric check left in the 3D pipeline, now that the deformed
      // state's correspondence comes from tracking rather than from a search.
      // `null` lets the backend use its own default rather than a second copy of
      // the number kept here.
      epipolar_tolerance: readTolerance(),
      outlier_sigma: readOutlierSigma(),
    });
  } catch (e) {
    stopRunListener?.();
    stopRunListener = null;
    state.running = false;
    api.busy(false);
    setStatusState('err', '3D 计算失败');
    log('error', 'hicorr_stereo', `3D 序列计算失败：${e}`);
    throw e;
  }
  return false;
}

/**
 * The 计算 button.
 *
 * It opens the settings rather than running with whatever was last set. That is
 * the point: a run started with parameters the user has forgotten about is the
 * failure this dialog exists to prevent.
 */
async function runCalculation() {
  if (!TAURI) { notWired('计算'); return; }
  if (!state.sequence) {
    toast('先打开一个图像序列。');
    return;
  }
  await openCalcParams();
}

/* ============================ the region of interest ============================ */

/**
 * A rect or ellipse draft as a normalised box.
 *
 * The two drag shapes are stored by their bounding box while they are being
 * drawn and, for the ellipse, converted to centre-and-axes on the way to the
 * backend -- because a box and an ellipse are the same thing only while you are
 * dragging one.
 */
function boxOf(shape) {
  if (shape.kind === 'ellipse' && shape.rx != null) {
    return {
      x0: shape.cx - shape.rx,
      y0: shape.cy - shape.ry,
      x1: shape.cx + shape.rx,
      y1: shape.cy + shape.ry,
    };
  }
  return {
    x0: Math.min(shape.x0, shape.x1),
    y0: Math.min(shape.y0, shape.y1),
    x1: Math.max(shape.x0, shape.x1),
    y1: Math.max(shape.y0, shape.y1),
  };
}

/** The draft as the backend's shape: an ellipse goes as centre and semi-axes. */
function toRoiShape(draft) {
  if (draft.kind !== 'ellipse') return draft;
  const b = boxOf(draft);
  return {
    kind: 'ellipse',
    cx: (b.x0 + b.x1) / 2,
    cy: (b.y0 + b.y1) / 2,
    rx: (b.x1 - b.x0) / 2,
    ry: (b.y1 - b.y0) / 2,
  };
}

/** Append the shape's outline to the current path, in screen coordinates. */
function addShapePath(ctx, vp, shape) {
  const px = (x) => vp.ox + x * vp.scale;
  const py = (y) => vp.oy + y * vp.scale;

  if (shape.kind === 'polygon') {
    shape.points.forEach(([x, y], i) => (i ? ctx.lineTo(px(x), py(y)) : ctx.moveTo(px(x), py(y))));
    ctx.closePath();
    return;
  }

  const b = boxOf(shape);
  if (shape.kind === 'ellipse') {
    const rx = ((b.x1 - b.x0) / 2) * vp.scale;
    const ry = ((b.y1 - b.y0) / 2) * vp.scale;
    // `ellipse` throws on a negative radius, and a drag that has not moved yet
    // gives exactly zero.
    if (rx > 0 && ry > 0) {
      ctx.ellipse(px((b.x0 + b.x1) / 2), py((b.y0 + b.y1) / 2), rx, ry, 0, 0, Math.PI * 2);
    }
    return;
  }
  ctx.rect(px(b.x0), py(b.y0), (b.x1 - b.x0) * vp.scale, (b.y1 - b.y0) * vp.scale);
}

/**
 * Fill the region a set of parts describes, by clipping rather than by
 * arithmetic.
 *
 * The parts are ANDed, and Canvas clips intersect: clipping to each part in turn
 * leaves exactly the points every part accepts. An inverted part is clipped as
 * "the image minus the shape" by giving the path the image rectangle as well and
 * asking for the even-odd rule -- which is the same trick the fill uses, applied
 * to the clip.
 *
 * Doing it this way means the tint the user sees *is* the region the run will
 * measure. Computing the intersection into a polygon and filling that would be a
 * second implementation of the same geometry, and it would be the one that
 * disagrees.
 */
function clipToParts(ctx, vp, parts) {
  if (!vp.extent) return false;
  const w = vp.extent.w * vp.scale;
  const h = vp.extent.h * vp.scale;
  for (const part of parts) {
    ctx.beginPath();
    if (part.inverted) ctx.rect(vp.ox, vp.oy, w, h);
    addShapePath(ctx, vp, part.shape);
    ctx.clip(part.inverted ? 'evenodd' : 'nonzero');
  }
  return true;
}

/** Draw one part's outline, so the pieces that make up a region are visible. */
function strokePart(ctx, vp, part) {
  const accent = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim();
  ctx.beginPath();
  addShapePath(ctx, vp, part.shape);
  ctx.strokeStyle = accent;
  ctx.lineWidth = 1.5;
  ctx.setLineDash(part.inverted ? [2, 3] : [6, 4]);
  ctx.globalAlpha = part.inverted ? 0.9 : 1;
  ctx.stroke();
  ctx.globalAlpha = 1;
  ctx.setLineDash([]);
}

/**
 * Draw a ROI in image coordinates, with a translucent fill.
 *
 * The committed region and the one being drawn go through the same path
 * builder: they are the same shape at different moments, and drawing them
 * differently would make the gesture look like something other than its result.
 */
function drawShape(ctx, vp, shape, { cursor = null } = {}) {
  if (!vp.extent) return;
  const accent = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim();

  ctx.save();
  clipToParts(ctx, vp, [{ shape, inverted: false }]);
  ctx.fillStyle = accent;
  ctx.globalAlpha = 0.10;
  ctx.fillRect(vp.ox, vp.oy, vp.extent.w * vp.scale, vp.extent.h * vp.scale);
  ctx.restore();

  strokePart(ctx, vp, { shape, inverted: false });

  if (shape.kind !== 'polygon') return;

  // A rubber band to the cursor, so a polygon being placed shows where the next
  // click would go. Without it, clicking into a concave outline is guesswork.
  if (cursor && shape.points.length) {
    const last = shape.points[shape.points.length - 1];
    ctx.beginPath();
    ctx.moveTo(vp.ox + last[0] * vp.scale, vp.oy + last[1] * vp.scale);
    ctx.lineTo(vp.ox + cursor.x * vp.scale, vp.oy + cursor.y * vp.scale);
    ctx.strokeStyle = accent;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
  // The vertices themselves. Past a few dozen this is a lasso, where the dots
  // would be a solid band along the path instead of information.
  if (shape.points.length <= 64) {
    ctx.fillStyle = accent;
    for (const [x, y] of shape.points) {
      ctx.beginPath();
      ctx.arc(vp.ox + x * vp.scale, vp.oy + y * vp.scale, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

/**
 * The subset windows, inside the ROI.
 *
 * Drawn as a lattice of lines rather than one rectangle per POI: a 640x480 frame
 * at rx = 20 has 30x23 = 690 subsets, and 690 stroked rectangles per redraw is
 * 690 paths for the same picture that 53 lines give. The lines are clipped to
 * the ROI, so what the user sees is exactly the subsets that will be measured.
 *
 * This is the answer to "how many speckles per subset": the boxes are drawn over
 * the actual pixels, at their actual size, so the count is something you look at
 * rather than something a number claims.
 */
function drawSubsetWindows(ctx, vp) {
  const grid = state.grid;
  if (!grid || !state.layers.subsets) return;
  if (!state.roi?.parts.length) return;
  // Below a dozen screen pixels per subset the lines fuse into a wash, which
  // reads as a filled region and is worse than drawing nothing.
  if (grid.step * vp.scale < 12) return;

  const accent = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim();
  const x1 = grid.x0 + (grid.nx - 1) * grid.step;
  const y1 = grid.y0 + (grid.ny - 1) * grid.step;
  // Half a subset past the outermost POI, so the boxes are closed.
  const pad = grid.step / 2;

  ctx.save();
  clipToParts(ctx, vp, state.roi.parts);
  ctx.beginPath();
  for (let i = 0; i < grid.nx; i += 1) {
    const x = vp.ox + (grid.x0 + i * grid.step - pad) * vp.scale;
    ctx.moveTo(x, vp.oy + (grid.y0 - pad) * vp.scale);
    ctx.lineTo(x, vp.oy + (y1 + pad) * vp.scale);
  }
  for (let j = 0; j < grid.ny; j += 1) {
    const y = vp.oy + (grid.y0 + j * grid.step - pad) * vp.scale;
    ctx.moveTo(vp.ox + (grid.x0 - pad) * vp.scale, y);
    ctx.lineTo(vp.ox + (x1 + pad) * vp.scale, y);
  }
  ctx.strokeStyle = accent;
  ctx.globalAlpha = 0.28;
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.restore();
  ctx.globalAlpha = 1;
}

/**
 * The ring around the selected POI, on whichever viewport is asked.
 *
 * One function for both viewports: the camera and the map are the same image
 * space, so a ring at a different place in each would mean one of them was
 * wrong. Black under white so it reads on a bright speckle and on a dark one.
 */
function drawSelectionRing(ctx, vp) {
  if (state.selectedPoi == null) return;
  if (state.kind === 'stereo') {
    // The cloud lives in the target's millimetre frame; the camera viewports
    // live in pixels. Ringing the point on a viewport whose coordinates are not
    // the cloud's would mark a spot nothing selected.
    if (vp !== state.resultVp) return;
    const cloud = state.cloud;
    if (!cloud?.points?.length) return;
    const pos = cloud.indices.indexOf(state.selectedPoi);
    if (pos < 0) return;
    const b = state.cloudBounds ?? boundsOf(cloud.points);
    const cx = vp.ox + (cloud.points[pos][0] - b.x0) * vp.scale;
    const cy = vp.oy + (cloud.points[pos][1] - b.y0) * vp.scale;
    ctx.beginPath();
    ctx.arc(cx, cy, 7, 0, Math.PI * 2);
    ctx.strokeStyle = '#000';
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    return;
  }
  if (!state.result) return;
  const poi = state.result.pois[state.selectedPoi];
  if (!poi) return;
  const cx = vp.ox + poi.x * vp.scale;
  const cy = vp.oy + poi.y * vp.scale;
  ctx.beginPath();
  ctx.arc(cx, cy, 7, 0, Math.PI * 2);
  ctx.strokeStyle = '#000';
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = 1.5;
  ctx.stroke();
}

/** The camera viewport's extra layers: the ROI, the subsets inside it, the selection. */
function drawCameraLayer(ctx, vp) {
  if (!vp.extent) return;
  drawSelectionRing(ctx, vp);

  // The one being drawn is shown whatever the layer switches say: the user is
  // in the middle of placing it, and a checkbox that hides the shape under the
  // cursor reads as a broken gesture rather than as a hidden layer.
  if (vp.draft) {
    drawShape(ctx, vp, vp.draft, { cursor: vp.cursor });
    return;
  }
  if (!state.roi?.parts.length || !state.layers.roi) {
    if (state.roi?.parts.length) drawSubsetWindows(ctx, vp);
    return;
  }

  const accent = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim();
  ctx.save();
  clipToParts(ctx, vp, state.roi.parts);
  ctx.fillStyle = accent;
  ctx.globalAlpha = 0.10;
  ctx.fillRect(vp.ox, vp.oy, vp.extent.w * vp.scale, vp.extent.h * vp.scale);
  ctx.restore();

  state.roi.parts.forEach((part) => strokePart(ctx, vp, part));
  drawSubsetWindows(ctx, vp);
}

/** Whether the draft encloses an area rather than being a click. */
function usableDraft(draft) {
  if (!draft) return false;
  if (draft.kind === 'polygon') {
    // Three vertices, and not all of them on one line.
    if (draft.points.length < 3) return false;
    let area = 0;
    const p = draft.points;
    for (let i = 0; i < p.length; i += 1) {
      const a = p[i];
      const b = p[(i + 1) % p.length];
      area += a[0] * b[1] - b[0] * a[1];
    }
    return Math.abs(area / 2) >= 1;
  }
  const b = boxOf(draft);
  return b.x1 - b.x0 >= 1 && b.y1 - b.y0 >= 1;
}

const ROI_HINT = {
  rect: '拖一个矩形；Esc 退出',
  ellipse: '拖出椭圆的外接框；Esc 退出',
  polygon: '逐点单击，双击或 Enter 闭合；Esc 取消',
  lasso: '按住拖出一圈，松手闭合；Esc 取消',
};

/**
 * Arm a ROI tool, or disarm with `null`.
 *
 * Disarming leaves the ROI in place: the mode is about what the next gesture
 * does, not about what is selected. 清除 is the separate, explicit way to drop
 * it. Pressing the armed tool again disarms, which is the only way out of
 * polygon mode that does not commit a half-drawn outline.
 */
function armRoi(tool) {
  const next = state.roiTool === tool ? null : tool;
  if (next && !state.sequence) {
    toast('先打开一个图像序列，才有地方画 ROI');
    return;
  }
  state.roiTool = next;
  state.left.mode = next ?? 'pan';
  state.left.cancelDraft();
  state.left.cv.style.cursor = next ? 'crosshair' : '';
  refreshToolbar();
  if (next) {
    setStatusState('busy', '框选 ROI');
    log('info', 'studio::roi', `ROI 模式：${ROI_HINT[next]}`);
  } else {
    setStatusState('ok', '就绪');
  }
}

/** Turn the crop latch on or off. */
function toggleCrop() {
  if (!state.roi?.parts.length && !state.roiCrop) {
    toast('裁剪要有东西可裁：先画一个 ROI');
    return;
  }
  state.roiCrop = !state.roiCrop;
  refreshToolbar();
  log('info', 'studio::roi', state.roiCrop
    ? '裁剪已开：接下来画的形状会从 ROI 里挖掉（再按 C 关掉）'
    : '裁剪已关：接下来画的形状会替换 ROI');
}

/** Install a drawn shape, replacing the ROI or cutting a hole in it. */
async function commitRoi(draft) {
  if (!usableDraft(draft)) {
    // A click in ROI mode is not a shape. Saying so beats replacing a good ROI
    // with a zero-area one.
    log('warn', 'studio::roi', '这一下太小，没算作一个区域');
    return;
  }
  const dims = state.sequence ? [state.sequence.width, state.sequence.height] : null;
  const shape = toRoiShape(draft);
  // 裁剪 with nothing to cut is a plain draw: there is no region for a hole to
  // be a hole in.
  const crop = state.roiCrop && state.roi?.parts.length > 0;
  // The part is `inverted`, so the region is `A && !B`: the drawing is
  // subtracted, not intersected. Every part is ANDed, so "subtract" is spelled
  // "add an inverted part" -- which is also what 反选 flips.
  const parts = crop
    ? [...state.roi.parts, { shape, inverted: true }]
    : [{ shape, inverted: false }];

  let stored;
  try {
    stored = await invoke('roi_set', { roi: { parts }, dims });
  } catch (e) {
    log('error', 'studio::roi', `设置 ROI 失败：${e}`);
    toast(String(e), 'err');
    return;
  }
  if (!stored) {
    // Only reachable when the *base* shape is off the image: a hole that misses
    // the image is dropped by the backend rather than emptying the region.
    log('warn', 'studio::roi', '这个形状不在图像里，保持原样');
    toast('这个形状不在图像里');
    return;
  }
  state.roi = stored;
  log('info', 'studio::roi', `${crop ? '挖掉' : 'ROI'} → ${roiSummary()}`);
  armRoi(null);
  // The result was computed over the old region, so it no longer describes the
  // region the next run will use.
  resetResult();
  await refreshGrid();
  state.left.draw();
  updateStatus();
}

/**
 * Flip the last shape between measured-inside and measured-outside.
 *
 * The last one, not the whole region: a user who has drawn a box and then a
 * circle means "the box, minus the circle", and `!(A && B)` -- the whole-region
 * inversion -- is `!A || !B`, which is not a region anyone asked for.
 */
async function invertRoi() {
  const parts = state.roi?.parts ?? [];
  if (!parts.length) {
    toast('还没有 ROI：先画一个形状，再反选');
    return;
  }
  const dims = state.sequence ? [state.sequence.width, state.sequence.height] : null;
  const flipped = parts.map((p, i) =>
    i === parts.length - 1 ? { ...p, inverted: !p.inverted } : p);
  let stored;
  try {
    stored = await invoke('roi_set', { roi: { parts: flipped }, dims });
  } catch (e) {
    log('error', 'studio::roi', `反选失败：${e}`);
    toast(String(e), 'err');
    return;
  }
  if (!stored) {
    toast('反选失败：这个形状不在当前图像里');
    return;
  }
  state.roi = stored;
  log('info', 'studio::roi', state.roi.parts.at(-1).inverted
    ? `最后一个形状改为挖除（${roiSummary()}）`
    : `最后一个形状改回测量（${roiSummary()}）`);
  resetResult();
  await refreshGrid();
  state.left.draw();
  updateStatus();
}

async function clearRoi() {
  if (!state.roi?.parts.length) {
    toast('现在没有 ROI，算的是全图。');
    return;
  }
  try {
    await invoke('roi_set', { roi: null, dims: null });
  } catch (e) {
    log('error', 'studio::roi', `清除 ROI 失败：${e}`);
    return;
  }
  state.roi = null;
  state.roiCrop = false;
  log('info', 'studio::roi', 'ROI 已清除，回到全图');
  resetResult();
  state.left.draw();
  refreshToolbar();
  updateStatus();
}

/**
 * Re-read the lattice the plan in force would use.
 *
 * The subset windows are drawn from this, so it has to be refreshed whenever the
 * radius or the frame size changes. It is the same `Grid::for_plan` the run
 * calls, so the preview cannot show a lattice the run would not use.
 */
async function refreshGrid() {
  if (!TAURI || !state.sequence) {
    state.grid = null;
    return;
  }
  try {
    state.grid = await invoke('grid_current', {
      dims: [state.sequence.width, state.sequence.height],
    });
  } catch (e) {
    state.grid = null;
    log('warn', 'studio::calc', `读取 POI 栅格失败：${e}`);
  }
}

/**
 * The colour map itself: the image, the lattice outline, the POI dots and the
 * selection ring.
 *
 * Split from `drawMapLayer` so the 矢量 and 剖面 views can use it as a
 * background. They are the same measurement seen a different way, so the map
 * behind them has to be the same picture -- a second `drawImage` call would be
 * a second place for the extent arithmetic to go wrong.
 */
function drawMapImage(ctx, vp) {
  // A stereo map is the camera's own image, point for point: the three matches
  // measured where each point landed in that camera, so the raster is drawn at
  // the image's own scale instead of through a lattice.
  if (state.kind === 'stereo') {
    const info = state.mapInfo;
    if (state.mapImage && info?.width && state.layers.map) {
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(
        state.mapImage,
        vp.ox,
        vp.oy,
        info.width * vp.scale,
        info.height * vp.scale,
      );
    }
    drawSelectionRing(ctx, vp);
    return;
  }
  if (!state.result) return;
  const g = state.result.grid;
  const half = g.step / 2;
  const x = vp.ox + (g.x0 - half) * vp.scale;
  const y = vp.oy + (g.y0 - half) * vp.scale;
  const w = g.nx * g.step * vp.scale;
  const h = g.ny * g.step * vp.scale;

  if (state.mapImage && state.layers.map) {
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(state.mapImage, x, y, w, h);
  }

  // The lattice's own outline, so the ROI is visible as a region rather than
  // bleeding into the checkerboard.
  if (state.layers.roi) {
    ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim();
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
    ctx.setLineDash([]);
  }

  // Where the points are, not just how many -- but only when there is no map
  // underneath. With one, the dots sit on top of the field and read as "the
  // result is a lattice", which is the opposite of what the map says: the colour
  // between the points is interpolated from them and is part of the result.
  // Below four screen pixels of spacing they also fuse into a band, which is
  // worse than drawing nothing.
  if (!state.mapImage && state.layers.grid && g.step * vp.scale >= 4) {
    ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim();
    ctx.globalAlpha = 0.75;
    for (const poi of state.result.pois) {
      ctx.fillRect(vp.ox + poi.x * vp.scale - 1, vp.oy + poi.y * vp.scale - 1, 2, 2);
    }
    ctx.globalAlpha = 1;
  }

  // The selected POI, drawn whether or not the lattice dots are on: a ring the
  // user asked for should not be hidden by a layer toggle they were not
  // thinking about.
  drawSelectionRing(ctx, vp);
}

/**
 * The colour bar, on the right edge of the viewport.
 *
 * Drawn in screen space (the viewport's transform is `dpr` only), so it stays
 * put while the map pans and zooms -- a scale that moved with the picture would
 * be unreadable exactly when the user is inspecting a detail.
 */
function drawColourBar(ctx, vp) {
  const info = state.mapInfo;
  const stops = state.rampStops;
  if (!info || !stops?.length || !state.layers.map) return;

  const w = 14;
  const h = Math.max(90, Math.min(vp.height * 0.58, 320));
  const x = vp.width - w - 26;
  const y = (vp.height - h) / 2;

  const gradient = ctx.createLinearGradient(0, y + h, 0, y);
  stops.forEach((colour, i) => gradient.addColorStop(i / Math.max(1, stops.length - 1), colour));
  ctx.fillStyle = gradient;
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = cssVar('--border');
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

  ctx.font = '10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'right';
  ctx.fillStyle = cssVar('--muted');
  ctx.fillText(fmtNum(info.max, 3), x - 5, y + 5);
  ctx.fillText(fmtNum(info.min, 3), x - 5, y + h - 5);
  ctx.fillText(variableLabel(), x - 5, y + h / 2);
}

/** The 云图 view: the map, and nothing else. */
function drawMapLayer(ctx, vp) {
  if (state.resultView !== 'rmap') return;
  drawMapImage(ctx, vp);
  drawColourBar(ctx, vp);
}

/* ============================ the three result views ============================ */

/** A CSS custom property, resolved once per draw. */
function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** The label the legend picker uses for a variable. */
function variableLabel() {
  return variablesFor().find(([key]) => key === state.variable)?.[1] ?? state.variable;
}

/**
 * A line plot in a screen-space rect.
 *
 * `series` is `[{ values, colour, label }]`, `xValues` is one x per point. One
 * panel serves 剖面 and 曲线 because they are the same drawing with a different
 * x axis, and a second implementation of "axes, gridlines, polyline" is a
 * second place for the ranges to disagree with the labels.
 *
 * A non-finite value breaks the line rather than being skipped: a gap in the
 * data has to look like a gap. Joining across it draws a measurement that was
 * never made.
 */
function plotPanel(ctx, rect, { title, xLabel, series, xValues }) {
  const { x, y, w, h } = rect;
  // `top` clears the title: the topmost gridline's label sits at `py`, and with
  // 20 it was printed on top of the title.
  const pad = { left: 52, right: 10, top: 28, bottom: 26 };
  const px = x + pad.left;
  const py = y + pad.top;
  const pw = Math.max(10, w - pad.left - pad.right);
  const ph = Math.max(10, h - pad.top - pad.bottom);

  ctx.save();
  ctx.fillStyle = cssVar('--panel2');
  ctx.globalAlpha = 0.92;
  ctx.fillRect(x, y, w, h);
  ctx.globalAlpha = 1;
  ctx.strokeStyle = cssVar('--border');
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

  const xs = xValues.length ? xValues : series[0]?.values.map((_, i) => i) ?? [];
  let x0 = Math.min(...xs);
  let x1 = Math.max(...xs);
  if (!Number.isFinite(x0) || !Number.isFinite(x1) || x1 - x0 < 1e-9) {
    x0 = 0;
    x1 = Math.max(1, xs.length - 1);
  }

  let lo = Infinity;
  let hi = -Infinity;
  for (const line of series) {
    for (const v of line.values) {
      if (!Number.isFinite(v)) continue;
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
    lo = 0;
    hi = 1;
  }
  if (hi - lo < 1e-9) {
    // A flat series has no range to draw. Half a unit each way keeps the line
    // in the middle instead of on an axis.
    lo -= 0.5;
    hi += 0.5;
  }

  const sx = (v) => px + ((v - x0) / (x1 - x0)) * pw;
  const sy = (v) => py + ph - ((v - lo) / (hi - lo)) * ph;

  ctx.font = '10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textBaseline = 'middle';

  // Four gridlines, labelled. Enough to read a value off, few enough to see the
  // curve through.
  for (let i = 0; i <= 4; i += 1) {
    const value = lo + ((hi - lo) * i) / 4;
    const gy = sy(value);
    ctx.strokeStyle = cssVar('--border');
    ctx.globalAlpha = 0.6;
    ctx.beginPath();
    ctx.moveTo(px, gy);
    ctx.lineTo(px + pw, gy);
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.fillStyle = cssVar('--muted');
    ctx.textAlign = 'right';
    ctx.fillText(fmtNum(value, 3), px - 6, gy);
  }

  ctx.fillStyle = cssVar('--muted');
  ctx.textAlign = 'left';
  ctx.fillText(fmtNum(x0, 0), px, py + ph + 12);
  ctx.textAlign = 'right';
  ctx.fillText(fmtNum(x1, 0), px + pw, py + ph + 12);
  ctx.textAlign = 'center';
  if (xLabel) ctx.fillText(xLabel, px + pw / 2, py + ph + 22);

  for (const line of series) {
    ctx.strokeStyle = cssVar(line.colour);
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    let drawing = false;
    line.values.forEach((v, i) => {
      if (!Number.isFinite(v) || xs[i] == null) {
        drawing = false;
        return;
      }
      const cx = sx(xs[i]);
      const cy = sy(v);
      if (drawing) ctx.lineTo(cx, cy);
      else ctx.moveTo(cx, cy);
      drawing = true;
    });
    ctx.stroke();

    // A dot per sample, because a line through twelve points does not say which
    // twelve. The user's question is "which frame is this value from", and a
    // continuous curve answers it only by interpolation.
    if (line.markers) {
      ctx.fillStyle = cssVar(line.colour);
      line.values.forEach((v, i) => {
        if (!Number.isFinite(v) || xs[i] == null) return;
        ctx.beginPath();
        ctx.arc(sx(xs[i]), sy(v), 2.6, 0, Math.PI * 2);
        ctx.fill();
      });
    }
  }

  ctx.textAlign = 'left';
  ctx.fillStyle = cssVar('--fg');
  ctx.fillText(title, x + 8, y + 11);
  // The legend sits on the same line as the title, right-aligned.
  ctx.textAlign = 'right';
  let legendX = x + w - 8;
  for (let i = series.length - 1; i >= 0; i -= 1) {
    const line = series[i];
    if (!line.label) continue;
    ctx.fillStyle = cssVar(line.colour);
    ctx.fillText(line.label, legendX, y + 11);
    legendX -= ctx.measureText(line.label).width + 10;
  }
  ctx.restore();
}

/** A value of the current variable at one POI row. */
function valueOf(poi) {
  const v = poi?.[state.variable];
  return Number.isFinite(v) ? v : NaN;
}

/** The POI nearest an image point, or null. */
function nearestPoi(point) {
  if (!state.result) return null;
  const { x0, y0, step, nx, ny } = state.result.grid;
  const ix = Math.round((point.x - x0) / step);
  const iy = Math.round((point.y - y0) / step);
  if (ix < 0 || iy < 0 || ix >= nx || iy >= ny) return null;
  const index = state.poiIndex?.get(iy * nx + ix);
  return index == null ? null : state.result.pois[index];
}

/**
 * 矢量: one arrow per POI, decimated until they stop overlapping.
 *
 * The scale is chosen so the longest vector is about 1.6 lattice steps long --
 * long enough to read the direction, short enough that neighbours do not cross.
 * A fixed scale would be useless across fields whose magnitudes differ by an
 * order of magnitude, which is the normal case in a load ramp.
 */
function drawVectorLayer(ctx, vp) {
  if (state.kind === 'stereo') return drawVector3d(ctx, vp);
  const result = state.result;
  if (!result) return;
  const g = result.grid;

  ctx.save();
  ctx.strokeStyle = cssVar('--border');
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 3]);
  const half = g.step / 2;
  ctx.strokeRect(
    vp.ox + (g.x0 - half) * vp.scale,
    vp.oy + (g.y0 - half) * vp.scale,
    g.nx * g.step * vp.scale,
    g.ny * g.step * vp.scale,
  );
  ctx.setLineDash([]);

  const spacing = g.step * vp.scale;
  // Below about 14 screen pixels per arrow the heads touch and the field turns
  // into a hatch, which reads as a texture rather than as directions.
  const every = state.vecEvery > 0 ? state.vecEvery : Math.max(1, Math.ceil(14 / Math.max(spacing, 1e-6)));

  let longest = 0;
  for (const poi of result.pois) {
    if (!poi.valid) continue;
    longest = Math.max(longest, Math.hypot(poi.u, poi.v));
  }
  // A field with nothing in it is not a field to magnify. Frame 0 is the
  // reference against itself, so this is the first thing the view is asked to
  // draw on every batch.
  if (longest < FLAT.u) {
    ctx.restore();
    state.vecInfo = { every, k: 1, drawn: 0, flat: true };
    return;
  }
  const target = 1.6 * g.step;
  const k = state.vecScale > 0 ? state.vecScale : target / longest;

  ctx.strokeStyle = cssVar('--accent');
  ctx.fillStyle = cssVar('--accent');
  ctx.lineWidth = 1.2;
  ctx.globalAlpha = 0.9;

  let drawn = 0;
  for (let iy = 0; iy < g.ny; iy += every) {
    for (let ix = 0; ix < g.nx; ix += every) {
      const index = state.poiIndex?.get(iy * g.nx + ix);
      if (index == null) continue;
      const poi = result.pois[index];
      if (!poi.valid) continue;
      const ax = vp.ox + poi.x * vp.scale;
      const ay = vp.oy + poi.y * vp.scale;
      const bx = ax + poi.u * k * vp.scale;
      const by = ay + poi.v * k * vp.scale;
      const len = Math.hypot(bx - ax, by - ay);
      if (len < 0.5) continue;

      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      // The head is a fixed fraction of the shaft, capped so a long arrow does
      // not grow a head bigger than the lattice.
      const head = Math.min(6, Math.max(2.5, len * 0.32));
      const angle = Math.atan2(by - ay, bx - ax);
      ctx.lineTo(bx - head * Math.cos(angle - 0.42), by - head * Math.sin(angle - 0.42));
      ctx.moveTo(bx, by);
      ctx.lineTo(bx - head * Math.cos(angle + 0.42), by - head * Math.sin(angle + 0.42));
      ctx.stroke();
      drawn += 1;
    }
  }
  ctx.globalAlpha = 1;
  ctx.restore();

  state.vecInfo = { every, k, drawn, flat: false };
}

/**
 * 矢量, stereo: one arrow per reconstructed point, (u, v) in the surface's own
 * millimetre frame.
 *
 * The cloud lives in the target's coordinates, so arrows and positions are in
 * the *same* units and k is a plain magnification -- no lattice step to convert
 * through. The pitch is derived from the cloud's own area, which survives any
 * grid step the run used.
 */
function drawVector3d(ctx, vp) {
  const cloud = state.cloud;
  if (!cloud?.points?.length) return;
  ctx.save();
  const b = state.cloudBounds ?? (state.cloudBounds = boundsOf(cloud.points));
  const n = cloud.points.length;
  // Area per point, square-rooted: the lattice pitch as well as anything, and
  // it needs no neighbour search.
  const pitch = Math.sqrt((b.w * b.h) / Math.max(n, 1));
  const spacing = pitch * vp.scale;
  const every = state.vecEvery > 0 ? state.vecEvery : Math.max(1, Math.ceil(14 / Math.max(spacing, 1e-6)));

  let longest = 0;
  for (const p of cloud.points) longest = Math.max(longest, Math.hypot(p[3], p[4]));
  if (longest < FLAT.u) {
    ctx.restore();
    state.vecInfo = { every, k: 1, drawn: 0, flat: true };
    return;
  }
  const k = state.vecScale > 0 ? state.vecScale : (1.6 * pitch) / longest;

  ctx.strokeStyle = cssVar('--accent');
  ctx.fillStyle = cssVar('--accent');
  ctx.lineWidth = 1.2;
  ctx.globalAlpha = 0.9;

  let drawn = 0;
  const step = Math.max(1, every);
  for (let i = 0; i < n; i += step) {
    const p = cloud.points[i];
    const ax = vp.ox + (p[0] - b.x0) * vp.scale;
    const ay = vp.oy + (p[1] - b.y0) * vp.scale;
    const bx = ax + p[3] * k * vp.scale;
    const by = ay + p[4] * k * vp.scale;
    const len = Math.hypot(bx - ax, by - ay);
    if (len < 0.5) continue;

    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    const head = Math.min(6, Math.max(2.5, len * 0.32));
    const angle = Math.atan2(by - ay, bx - ax);
    ctx.lineTo(bx - head * Math.cos(angle - 0.42), by - head * Math.sin(angle - 0.42));
    ctx.moveTo(bx, by);
    ctx.lineTo(bx - head * Math.cos(angle + 0.42), by - head * Math.sin(angle + 0.42));
    ctx.stroke();
    drawn += 1;
  }
  ctx.globalAlpha = 1;
  ctx.restore();

  state.vecInfo = { every, k, drawn, flat: false };
}

/** The line a profile is taken along, while it is being drawn. */
function drawProfileLine(ctx, vp, line, inProgress) {
  ctx.save();
  ctx.strokeStyle = cssVar('--accent');
  ctx.lineWidth = inProgress ? 1.5 : 2;
  ctx.setLineDash(inProgress ? [6, 4] : []);
  ctx.beginPath();
  ctx.moveTo(vp.ox + line.x0 * vp.scale, vp.oy + line.y0 * vp.scale);
  ctx.lineTo(vp.ox + line.x1 * vp.scale, vp.oy + line.y1 * vp.scale);
  ctx.stroke();
  ctx.setLineDash([]);
  // Endpoints, so a line that is nearly horizontal is still distinguishable
  // from a row of the lattice.
  for (const [px, py] of [[line.x0, line.y0], [line.x1, line.y1]]) {
    ctx.beginPath();
    ctx.arc(vp.ox + px * vp.scale, vp.oy + py * vp.scale, 3, 0, Math.PI * 2);
    ctx.fillStyle = cssVar('--accent');
    ctx.fill();
  }
  ctx.restore();
}

/**
 * 剖面: the field sampled along a line the user draws.
 *
 * Nearest POI, not bilinear. Interpolating between measured points invents
 * values; the profile is a readout of the measurements that exist along a line,
 * and a flat step between neighbours is what that actually looks like.
 */
function drawProfileLayer(ctx, vp) {
  if (state.kind === 'stereo') return drawProfile3d(ctx, vp);
  const result = state.result;
  if (!result) return;

  ctx.save();
  ctx.globalAlpha = 0.42;
  drawMapImage(ctx, vp);
  ctx.restore();
  ctx.save();
  ctx.globalAlpha = 0.75;
  drawColourBar(ctx, vp);
  ctx.restore();

  const line = state.profile;
  if (!line) return;
  drawProfileLine(ctx, vp, line, false);

  const steps = 240;
  const dx = line.x1 - line.x0;
  const dy = line.y1 - line.y0;
  const length = Math.hypot(dx, dy);
  if (length < 1e-6) return;

  const values = [];
  const xs = [];
  for (let i = 0; i <= steps; i += 1) {
    const t = i / steps;
    const poi = nearestPoi({ x: line.x0 + dx * t, y: line.y0 + dy * t });
    values.push(poi ? valueOf(poi) : NaN);
    xs.push(t * length);
  }

  // A panel in the corner rather than a separate pane: the line and its profile
  // have to be seen together, and a pane below the viewport would put them in
  // two different places on screen.
  const w = Math.min(430, Math.max(240, vp.width * 0.42));
  const h = Math.min(200, Math.max(140, vp.height * 0.42));
  plotPanel(ctx, { x: vp.width - w - 12, y: vp.height - h - 12, w, h }, {
    title: `${variableLabel()} · 剖面 ${fmtNum(length, 0)} px`,
    xLabel: 'px',
    xValues: xs,
    series: [{ values, colour: '--accent', label: '' }],
  });
}

/**
 * 剖面, stereo: the same line gesture, read against the cloud.
 *
 * The cloud lives in the target's millimetre frame and the result viewport's
 * extent is the cloud's bounds, so a line drawn here is already in cloud
 * coordinates -- nearest point by plain distance, no lattice indexing (the
 * cloud only carries the points that measured).
 */
function drawProfile3d(ctx, vp) {
  const cloud = state.cloud;
  if (!cloud?.points?.length) return;

  ctx.save();
  drawCloudLayer(ctx, vp);
  ctx.restore();
  ctx.save();
  ctx.globalAlpha = 0.75;
  drawColourBar(ctx, vp);
  ctx.restore();

  const line = state.profile;
  if (!line) return;
  drawProfileLine(ctx, vp, line, false);

  const steps = 240;
  const dx = line.x1 - line.x0;
  const dy = line.y1 - line.y0;
  const length = Math.hypot(dx, dy);
  if (length < 1e-6) return;

  const col = state.variable === 'v' ? 4 : state.variable === 'w' ? 5 : 3;
  const values = [];
  const xs = [];
  for (let i = 0; i <= steps; i += 1) {
    const t = i / steps;
    const px = line.x0 + dx * t;
    const py = line.y0 + dy * t;
    // Nearest reconstructed point. A straight scan of a few thousand points
    // per sample is still only a few hundred thousand comparisons -- cheaper
    // than any index would be to maintain for one line.
    let best = -1;
    let bestD = Infinity;
    for (let j = 0; j < cloud.points.length; j += 1) {
      const p = cloud.points[j];
      const d = (p[0] - px) * (p[0] - px) + (p[1] - py) * (p[1] - py);
      if (d < bestD) { bestD = d; best = j; }
    }
    const v = best >= 0 ? cloud.points[best][col] : NaN;
    values.push(Number.isFinite(v) ? v : NaN);
    xs.push(t * length);
  }

  const w = Math.min(430, Math.max(240, vp.width * 0.42));
  const h = Math.min(200, Math.max(140, vp.height * 0.42));
  plotPanel(ctx, { x: vp.width - w - 12, y: vp.height - h - 12, w, h }, {
    title: `${variableLabel()} · 剖面 ${fmtNum(length, 1)} mm`,
    xLabel: 'mm',
    xValues: xs,
    series: [{ values, colour: '--accent', label: '' }],
  });
}

/**
 * 曲线: one POI's value across every frame of the batch.
 *
 * The point is whatever is selected in the table or on the map -- the same
 * selection the other views ring in white -- so "what is this point doing over
 * time" is one click away from "what is this point".
 */
function drawCurveLayer(ctx, vp) {
  if (state.kind === 'stereo') return drawCurve3d(ctx, vp);
  const series = state.curve;
  if (!series) return;

  const values = series[state.variable] ?? [];
  const finite = values.filter((v) => Number.isFinite(v));
  const lo = finite.length ? Math.min(...finite) : 0;
  const hi = finite.length ? Math.max(...finite) : 0;

  const w = Math.min(vp.width - 24, 760);
  const h = Math.min(vp.height - 24, 420);
  plotPanel(ctx, { x: (vp.width - w) / 2, y: (vp.height - h) / 2, w, h }, {
    title: `${variableLabel()} · 第 ${series.x.toFixed(0)},${series.y.toFixed(0)} 点的时程` +
      ` · ${fmtNum(lo, 3)} … ${fmtNum(hi, 3)}`,
    xLabel: '帧',
    xValues: series.frames,
    series: [{ values, colour: '--accent', label: '', markers: true }],
  });
}

/**
 * 曲线, stereo: one lattice point's u, v, w across every frame.
 *
 * `stereo_series` answers with the *whole* sequence -- NaN where the point
 * missed a frame -- so a gap in the material reads as a gap, not as a
 * renumbered timeline.
 */
function drawCurve3d(ctx, vp) {
  const series = state.curve3d;
  if (!series) return;

  const key = state.variable === 'v' ? 'v' : state.variable === 'w' ? 'w' : 'u';
  const values = series[key] ?? [];
  const finite = values.filter((v) => Number.isFinite(v));
  const lo = finite.length ? Math.min(...finite) : 0;
  const hi = finite.length ? Math.max(...finite) : 0;

  const w = Math.min(vp.width - 24, 760);
  const h = Math.min(vp.height - 24, 420);
  plotPanel(ctx, { x: (vp.width - w) / 2, y: (vp.height - h) / 2, w, h }, {
    title: `${variableLabel()} · 第 ${series.x.toFixed(0)},${series.y.toFixed(0)} 点的时程` +
      ` · ${fmtNum(lo, 4)} … ${fmtNum(hi, 4)} mm`,
    xLabel: '帧',
    xValues: series.frames,
    series: [{ values, colour: '--accent', label: '', markers: true }],
  });
}

/**
 * Fetch the selected 3D point's time history.
 *
 * The selection names a *lattice* index -- the identity that survives a point
 * failing in some frames -- and the backend walks the stored batch, so this is
 * one round trip per selection, not one per frame.
 */
async function refreshCurve3d() {
  const index = state.selectedPoi;
  if (index == null || !state.stereoBatch) {
    state.curve3d = null;
    state.curve3dFor = -1;
    return;
  }
  try {
    state.curve3d = await invoke('stereo_series', { index });
    state.curve3dFor = index;
  } catch (e) {
    state.curve3d = null;
    state.curve3dFor = -1;
    log('warn', 'hicorr_stereo', `读取时程失败：${e}`);
  }
  state.resultVp?.draw();
  updateResultOverlay();
}

/** Install a dragged line as the profile. */
function commitProfile(line) {
  if (!line || Math.hypot(line.x1 - line.x0, line.y1 - line.y0) < 2) {
    log('warn', 'studio::result', '这条线太短，没算作剖面');
    return;
  }
  state.profile = { x0: line.x0, y0: line.y0, x1: line.x1, y1: line.y1 };
  log('info', 'studio::result',
    `剖面：(${line.x0.toFixed(0)}, ${line.y0.toFixed(0)}) → ` +
    `(${line.x1.toFixed(0)}, ${line.y1.toFixed(0)})`);
  state.resultVp?.draw();
  updateResultOverlay();
}

/**
 * Fetch the selected POI's time history.
 *
 * The batch is the only source: a single-frame run has one sample per series,
 * which the curve view draws as a single point rather than pretending to a
 * trend.
 */
async function refreshCurve() {
  const index = state.selectedPoi;
  if (index == null || !state.batch) {
    state.curve = null;
    state.curveFor = -1;
    return;
  }
  try {
    state.curve = await invoke('poi_series', { index });
    state.curveFor = index;
  } catch (e) {
    state.curve = null;
    state.curveFor = -1;
    log('warn', 'studio::result', `读取时程失败：${e}`);
  }
  // Redrawn here rather than by the caller: the fetch is asynchronous, so the
  // draw that follows the click happens before the series arrives and nothing
  // else would put it on screen.
  state.resultVp?.draw();
  updateResultOverlay();
}

/* ============================ the 3D half ============================ */

/**
 * The standard calibration flags, named after the parameter they hold.
 *
 * The backend speaks OpenCV's CALIB_* names; the window speaks Chinese. The
 * mapping lives here rather than in a backend enum because it is a *presentation*
 * decision -- the backend would have to grow a label field for every flag, and
 * then two places would have to agree on wording.
 */
const CALIB_FLAGS = [
  ['fixPrincipalPoint', '固定主点', 'cx / cy 不动'],
  ['fixFocalLength', '固定焦距', 'fx / fy 不动'],
  ['fixSkew', '固定偏斜', 'fs 不动'],
  ['fixK1', '固定 k1', '一阶径向'],
  ['fixK2', '固定 k2', '二阶径向'],
  ['fixK3', '固定 k3', '三阶径向'],
  ['zeroTangentialDist', '切向畸变置零', 'p1 / p2 = 0'],
];

/**
 * Pick the calibration images: load them, solve nothing.
 *
 * The dialog is the same one the speckle import uses, because the question is
 * the same -- which images, paired how -- and two dialogs for it would drift.
 *
 * What the dialog's 确定 does is `loadCalibImages`, not a solve. A folder whose
 * pairing is wrong has to be *visible* in the two viewports before anything is
 * computed, and a solve is the one step a user re-runs after changing the board
 * or a flag -- making that step start with a file picker is what this split is
 * for. The toolbar's 求解 is the solve.
 */
function calibImages() {
  if (!TAURI) { notWired('标定图像'); return; }
  pairDialog({
    title: '标定对话框',
    intro:
      '选标定图像文件夹：文件名以 _0 / _1 结尾、成对出现。载入后先在两个视口里核对配对，' +
      '再点工具栏「求解」开始计算（斑点检测 → 圆点阵列排序 → 张氏内参初值 → 全场非线性细化）。' +
      '靶面用工具栏「标定板」设定：常规靶面填行列数与间距；出框的靶面勾「自动检测」，尺寸从图像本身量。',
    mode: 'calib',
    okLabel: '载入图像',
    onOk: (picked) => loadCalibImages(picked),
  });
}

/**
 * Put the chosen folder on screen and remember it for 求解.
 *
 * Nothing is measured here. `pendingCalib` is what makes the solve one click:
 * the folder, the pairing and the flags are all in it, so a second 求解 after
 * a board change re-runs the same job rather than asking again.
 */
async function loadCalibImages({ layout, first, second, rows, flags }) {
  if (!first) {
    toast('没有选文件夹', 'err');
    return;
  }
  if (!rows.length) {
    toast('没有选中任何一对', 'err');
    return;
  }
  const right = layout === 'split' ? second : null;
  let infos;
  try {
    infos = await invoke('open_stereo', { first, second: right });
  } catch (e) {
    log('error', 'hicorr_io', `标定图像没能载入：${e}`);
    toast(String(e), 'err');
    return;
  }
  if (!requireStereo('载入标定图像')) return;
  state.rightSequence = infos[1] ?? null;
  state.pendingCalib = { layout, first, second: right, flags };
  await adoptSequence(infos[0], { speckle: false });
  setWorkflow('calib');
  setStage('calib');
  log('info', 'hicorr_stereo',
    `载入标定图像 ${infos[0].frames.length} 对 · ${first}${right ? ' + ' + right : ''} · ` +
    '点「求解」开始计算');
  toast(`已载入 ${infos[0].frames.length} 对标定图像，点工具栏「求解」开始计算`, 'ok');
  renderSpecklePanel();
}

/**
 * Ask for the reprojection threshold, then solve.
 *
 * The number decides which frames the calibration is allowed to see, so it is
 * asked rather than assumed -- but asked *once per solve*, not once per folder:
 * the images are already loaded and re-picking them is the step this dialog
 * exists to avoid.
 */
function askThreshold() {
  return new Promise((resolve) => {
    const box = el('div');
    box.id = 'thrdlg';
    box.innerHTML = `
      <div class="modebox">
        <h2>求解标定</h2>
        <p>流程：左右相机各自单目标定 → 剔除单目重投影超过阈值的帧 → 用剩下的每一对单独求外参
           → 取重投影误差最小的一对作为最终结果。</p>
        <div class="grid">
          <label class="wide">重投影阈值 (px)
            <input type="number" min="0.01" step="0.01" data-f="thr" value="${state.calibThreshold}">
          </label>
        </div>
        <p class="hint">左、右任一相机的单目重投影误差超过这个值，这一对就不参与外参求解。
          阈值越小留下的帧越少，0.1 px 是「靶面拍稳了」的分界。</p>
        <footer>
          <button class="btn" data-act="cancel">取消</button>
          <button class="btn primary" data-act="ok">求解</button>
        </footer>
      </div>`;
    document.body.appendChild(box);
    const input = box.querySelector('[data-f="thr"]');
    input.focus();
    input.select();
    const done = (value) => { box.remove(); resolve(value); };
    box.addEventListener('click', (event) => {
      const act = event.target.closest('[data-act]')?.dataset.act;
      if (!act) return;
      if (act === 'cancel') { done(null); return; }
      const value = Number(input.value);
      if (!Number.isFinite(value) || value <= 0) {
        toast('阈值要是一个正数（像素）', 'err');
        return;
      }
      done(value);
    });
    box.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') done(null);
      if (event.key === 'Enter') box.querySelector('[data-act="ok"]').click();
    });
  });
}

/**
 * 求解: solve the images the dialog loaded, or ask for images first.
 *
 * The backend takes the *folder*, not the dialog's row selection: `pairs_in`
 * re-reads it. So the solve is the same call whether the user ticked three rows
 * or fifty-four, and `rows` is only what the dialog had to show.
 */
async function stereoCalibrate() {
  if (!TAURI) { notWired('求解标定'); return; }
  if (!state.pendingCalib) {
    // Nothing loaded: the dialog is the first half of the job, and it says so
    // when it finishes.
    calibImages();
    return;
  }
  const threshold = await askThreshold();
  if (threshold == null) return;
  state.calibThreshold = threshold;
  await runStereoCalibration({ ...state.pendingCalib, threshold });
}

/** Run the solve, for the folder `pendingCalib` (or the dialog) named. */
async function runStereoCalibration({ layout, first, second, flags, threshold }) {
  if (!first) {
    toast('没有选文件夹', 'err');
    return;
  }
  const limit = Number.isFinite(threshold) ? threshold : state.calibThreshold;
  toast(`正在单目标定并求解（阈值 ${limit} px）…`, 'info');
  const started = performance.now();
  let solved;
  try {
    solved = await invoke('stereo_calibrate', {
      first,
      second: layout === 'split' ? second : null,
      board: state.board,
      distance: null,
      flags,
      threshold: limit,
    });
  } catch (e) {
    log('error', 'hicorr_stereo', `标定失败：${e}`);
    toast(String(e), 'err');
    return;
  }
  // The backend answers {rig, summary}: `rig` is this calibration's index for
  // calib_report / calib_overlay / stereo_select, and every solve adds a node
  // -- a re-run after improving the detector keeps the old numbers visible.
  const summary = solved.summary;
  registerCalib({ id: solved.rig, summary, dir: first, second: layout === 'split' ? second : null });
  state.stereo = summary;
  const seconds = (performance.now() - started) / 1000;
  log('info', 'hicorr_stereo',
    `标定完成：${summary.used} 位姿（${summary.failed} 剔除）· rms ${fmtNum(summary.rms, 3)} px · ` +
    `fx ${fmtNum(summary.fx, 1)} · fy ${fmtNum(summary.fy, 1)} · ` +
    `cx ${fmtNum(summary.cx, 1)} · cy ${fmtNum(summary.cy, 1)} · ` +
    `基线 ${fmtNum(summary.baseline, 2)} mm · 工作距离 ${summary.distance ? fmtNum(summary.distance, 1) + ' mm' : '未记录'} · ` +
    `${seconds.toFixed(1)} s`);
  log('info', 'hicorr_stereo', `标定文件：${summary.path}`);
  toast(`标定完成：${summary.used} 位姿，rms ${fmtNum(summary.rms, 3)} px`, 'ok');

  // The images the solve was made from stay on screen, so the tree and both
  // viewports show what was just solved. The dialog already loaded them, so
  // this only fires when the session moved on -- a specimen pair imported
  // between picking the poses and pressing 求解. `speckle: false`: these are
  // the calibration's poses, and the 标定 tree files them, not the 散斑 one.
  if (state.sequence?.dir !== first || state.sequenceRole !== 'calib') {
    try {
      const infos = await invoke('open_stereo', {
        first,
        second: layout === 'split' ? second : null,
      });
      if (!requireStereo('标定图像')) return;
      state.rightSequence = infos[1] ?? null;
      await adoptSequence(infos[0], { speckle: false });
    } catch (e) {
      log('warn', 'hicorr_stereo', `标定图像没能载入视口：${e}`);
    }
  }

  // Solving is a calibration job whatever the strip said a second ago: a solve
  // started from the menu in the middle of a DIC session leaves the ROI tools
  // over a folder of poses.
  setWorkflow('calib');
  setStage('calib');
  await refreshCalibReport(solved.rig);
  // The two lines that explain the result: what each camera measures on its own
  // frames, and which frame the extrinsics came from.
  const report = state.calib;
  if (report?.mono) {
    log('info', 'hicorr_stereo',
      `单目标定：相机 1 rms ${fmtNum(report.mono[0].rms, 3)} px · ` +
      `相机 2 rms ${fmtNum(report.mono[1].rms, 3)} px · 阈值 ${fmtNum(limit, 3)} px · ` +
      `${report.poses.filter((p) => p.used).length}/${report.poses.length} 对留下`);
  }
  if (report?.chosen_stem) {
    const pose = report.poses.find((p) => p.stem === report.chosen_stem);
    log('info', 'hicorr_stereo',
      `外参取自 ${report.chosen_stem}（该帧重投影 ${fmtNum(pose?.rms, 3)} px）`);
  }
  await loadOverlay(state.frame);
  selectResultTab('rcalib');
  renderStereo();
}

/** The calibration in force, or a line saying there is none. */
async function stereoReport() {
  if (!TAURI) { notWired('标定报告'); return; }
  let summary = state.stereo;
  if (!summary) {
    // The backend answers with {rig, summary} or null: the rig index matters
    // to the tree, the summary is what this log line is about.
    try { summary = (await invoke('stereo_status'))?.summary ?? null; } catch (e) { summary = null; }
  }
  if (!summary) {
    toast('还没有标定', 'err');
    return;
  }
  state.stereo = summary;
  log('info', 'hicorr_stereo',
    `标定：${summary.used} 位姿 · rms ${fmtNum(summary.rms, 3)} px · 极线最差 ` +
    `${fmtNum(summary.worst_epipolar, 3)} px · fx ${fmtNum(summary.fx, 1)} · ` +
    `基线 ${fmtNum(summary.baseline, 2)} mm · ${summary.path}`);
  toast(`rms ${fmtNum(summary.rms, 3)} px · 基线 ${fmtNum(summary.baseline, 2)} mm`, 'ok');
  // The poses that nearly failed are the ones that decide whether this is a
  // camera or an average, so they are named rather than counted.
  const worst = (summary.poses ?? []).filter((p) => p.rms != null).slice(0, 5);
  if (worst.length) {
    log('info', 'hicorr_stereo',
      `最差位姿：${worst.map((p) => `${p.stem} ${fmtNum(p.rms, 3)} px`).join(' · ')}`);
  }
  const dropped = (summary.poses ?? []).filter((p) => p.reason);
  if (dropped.length) {
    log('warn', 'hicorr_stereo',
      `剔除 ${dropped.length} 个位姿：` +
      dropped.slice(0, 5).map((p) => `${p.stem}（${p.reason}）`).join(' · '));
  }
}

/**
 * Reconstruct the current frame pair.
 *
 * The *reference* frame is what the two cameras see first; the target is the
 * frame in the tree. Both cameras' frames come from the session, so the pairing
 * is the same one the viewports show.
 */
async function stereoRun() {
  if (!TAURI) { notWired('3D 序列重建'); return; }
  if (state.kind !== 'stereo') {
    toast('先切到 3D-DIC 模式（文件 → 导入图像对）', 'err');
    return;
  }
  if (!state.stereo) {
    try { state.stereo = (await invoke('stereo_status'))?.summary ?? null; } catch (e) { state.stereo = null; }
  }
  if (!state.stereo) {
    toast('还没有标定：标定 → 求解标定…', 'err');
    return;
  }
  if (!state.sequence) {
    toast('先打开散斑序列（工具栏「散斑」）', 'err');
    return;
  }

  // The sequence run, not a single pair: the timeline is the product, and one
  // frame is the sequence with first == last.
  //
  // This entry runs with the plan in force, which is what makes it a one-click
  // repeat of a run the user has already tuned; 计算设置 (F9) is where the
  // parameters are changed. `startStereoBatch` reports through the run dialog's
  // own object, and there is no dialog here -- the previous version passed a
  // bare `api`, which is not defined at module scope, so this command threw a
  // ReferenceError before the first frame and never ran at all.
  const reference = state.reference ?? 0;
  const end = state.sequence.frames.length - 1;
  const api = {
    // The status bar, because there is no dialog to disable. The real progress
    // arrives as `hicorr://stereo/progress` events, which `onStereoProgress`
    // writes straight into the progress pane.
    busy: (on) => setStatusState(on ? 'busy' : 'ok', on ? '3D 计算中' : '就绪'),
    progress: () => {},
  };
  try {
    await startStereoBatch(reference, end, api);
  } catch (e) {
    toast(String(e), 'err');
  }
}

/// The stereo/progress event: same shape as the 2D one's numbers, so the run
/// dialog's progress pane shows a 3D run without caring which kind it is.
function onStereoProgress(p) {
  state.runProgress = {
    done: p.done, total: p.total, frame: p.target,
    reconstructed: p.reconstructed, points: p.points,
  };
  // `api` is the run dialog's own object, held for the duration of the run. This
  // function is at module scope and used to reference a bare `api`, which is not
  // defined here -- every progress event threw a ReferenceError before it could
  // draw, which is why a 3D run showed no progress at all.
  state.runApi?.progress?.(
    p.done,
    p.total,
    `3D 重建 ${p.done}/${p.total} · ${fmtInt(p.reconstructed)} 点`,
  );
  if (p.done === 0) {
    // The opening event: the lattice size, before any frame has been measured.
    // 200 000 points is what a 5 px step means on a 2448 x 2048 frame, and the
    // cost per frame is proportional to it.
    log(
      'info',
      'hicorr_stereo',
      `POI ${fmtInt(p.points)} 个 · 共 ${p.total} 帧。3D 每点约 0.15 ms，点数是每帧耗时的唯一主因。`,
    );
  }
  if (p.done === 1) {
    // The lattice size is what decides the cost of every later frame, and it is
    // set by the toolbar's step -- which a user has no reason to connect to
    // minutes per frame until they see both numbers on one line.
    log(
      'info',
      'hicorr_stereo',
      `POI ${fmtInt(p.points)} 个 · 首帧 ${fmtNum(p.elapsed_ms, 0)} ms`,
    );
  }
  renderProgressPane();
  updateStatus();
}

/// The stereo/done event: store the batch, redraw everything that reads it.
async function onStereoDone(report) {
  // One set of listeners per run, as in `finishRun`. Without this the five
  // handlers `listenRun` installed stayed registered, so the next run's event
  // fired every earlier copy of this function too -- and each one rebuilt the
  // batch, the timeline and the cloud from the same payload.
  stopRunListener?.();
  stopRunListener = null;
  state.running = false;
  // `state.runApi`, not a bare `api`: this is module scope and there is no `api`
  // here. The bare reference threw before `state.stereoBatch` was set, so a
  // finished 3D run stored nothing, drew no cloud and left the result strip on
  // whatever tab it was already on.
  state.runApi?.busy?.(false);
  state.stereoBatch = report;
  state.stereoFrameIndex = null;
  state.runProgress = null;
  renderProgressPane();
  renderTimeline();
  renderStereoPipeline();

  // `stats`, which is what `StereoBatchReport` sends: one entry per frame of
  // `{target, valid, pois, mean_zncc, total_ms}`, and `valid` is the
  // reconstructed count. This used to read `report.frames[].reconstructed` -- a
  // field the backend does not have -- so the list was always empty, no frame
  // was ever fetched, and a run that had just reconstructed thousands of points
  // left the viewport on 尚无三维点云. Silent, because `?? []` turned the missing
  // field into "no frames" rather than into an error.
  const stats = report.stats ?? [];
  // The last frame that reconstructed anything, for the same reason as the 2D
  // path: the reference frame's cloud is real but its displacement is zero, and
  // a cloud coloured by `u` is then a single flat colour.
  const measured = stats.filter((s) => s.valid > 0);
  const target = measured.length ? measured[measured.length - 1].target : stats[0]?.target;
  if (target != null) await showStereoFrame(target);

  const last = stats[stats.length - 1];
  // Per-frame times, because "20 minutes for 10 frames" is a fact about the run
  // that the window should not make the user measure by hand.
  const times = stats.map((s) => s.total_ms).filter((t) => Number.isFinite(t));
  const sorted = [...times].sort((a, b) => a - b);
  const median = sorted.length ? sorted[Math.floor(sorted.length / 2)] : 0;
  const slowest = sorted.length ? sorted[sorted.length - 1] : 0;
  log(
    'info',
    'hicorr_stereo',
    `3D 序列计算${report.cancelled ? '已停止' : '完成'}：${stats.length} 帧 · ` +
      `末帧 ${last ? fmtInt(last.valid) + ' 点' : '无'} · ` +
      `每帧中位 ${fmtNum(median, 0)} ms、最慢 ${fmtNum(slowest, 0)} ms · ` +
      `共 ${(report.total_ms / 1000).toFixed(1)} s`,
  );
  // The architecture, in the one place a user can check it against their own
  // data: one stereo match for the whole run, and the number of points it
  // reconstructed, which is the ceiling on every frame that follows.
  if (Number.isFinite(report.reference_ms)) {
    const ceiling = report.points
      ? ` / ${fmtInt(report.points)} (${fmtNum((report.reference_reconstructed / report.points) * 100, 0)}%)`
      : '';
    log(
      'info',
      'hicorr_stereo',
      `立体匹配只做了一次：参考态 ${fmtNum(report.reference_ms, 0)} ms、` +
        `${fmtInt(report.reference_reconstructed)}${ceiling} 点。` +
        `之后每帧两次 2D 跟踪加三角化，不再做极线搜索。`,
    );
  }
  const residuals = stats.map((s) => s.epipolar_rms).filter((v) => Number.isFinite(v));
  if (residuals.length) {
    const worst = Math.max(...residuals);
    const mean = residuals.reduce((a, b) => a + b, 0) / residuals.length;
    log(
      worst > 1.5 ? 'warn' : 'info',
      'hicorr_stereo',
      `极线残差：均值 ${fmtNum(mean, 3)} px、最差 ${fmtNum(worst, 3)} px。` +
        `这是左右两次跟踪是否还指同一个物点的几何判据，偏大说明标定或景深出了标定体积。`,
    );
  }
  // The neighbourhood filter's own count. It is logged separately from the
  // residual because the two catch different failures: the residual catches a
  // correspondence off its epipolar line, the filter catches one that sits
  // exactly on it and points at the wrong depth. A high rate here with a low
  // residual is the signature of that second failure, and it is worth a warning
  // rather than a number in a panel nobody opens.
  const dropped = stats.reduce((a, s) => a + (s.outliers ?? 0), 0);
  if (dropped > 0) {
    const perFrame = dropped / Math.max(stats.length, 1);
    const share = stats[0]?.pois ? perFrame / stats[0].pois : 0;
    log(
      share > 0.1 ? 'warn' : 'info',
      'hicorr_stereo',
      `离群剔除：共 ${fmtInt(dropped)} 点（每帧 ${fmtNum(perFrame, 0)}，` +
        `约 ${fmtNum(share * 100, 1)}%）。` +
        (share > 0.1
          ? '比例偏高：先看标定 RMS 与极线残差，再考虑放宽阈值。'
          : '这是沿极线方向的错峰，几何上自洽，只有邻域能看出来。'),
    );
  }
  toast(report.cancelled ? '3D 计算已停止' : `3D 序列计算完成：${stats.length} 帧`, 'ok');
  selectResultTab('r3d');
  setStage('speckle');
  // Same as the 2D path: a finished run closes its own dialog. Without this the
  // window stayed open with 停止计算 already reset to 取消, so the only way out
  // was the title bar's ×, and the cloud it had just computed was behind it.
  state.runApi?.close();
}

/// Fetch one frame's cloud out of the stored batch and show it. Used by
/// showFrame in stereo mode: flipping through the timeline must flip the
/// point cloud with it, not leave yesterday's frame on screen.
async function showStereoFrame(target) {
  if (!TAURI) return;
  try {
    const cloud = await invoke('stereo_frame', { index: target });
    state.stereoFrameIndex = target;
    state.cloud = cloud;
    state.cloudBounds = cloud ? boundsOf(cloud.points) : null;
    if (cloud && cloud.points.length) {
      if (!state.rampStops?.length) {
        try { state.rampStops = await invoke('map_ramp', { steps: 12 }); } catch (e) { /* keep default */ }
      }
      state.resultVp?.setExtent(
        Math.max(state.cloudBounds.w, 1e-3),
        Math.max(state.cloudBounds.h, 1e-3),
      );
    }
    state.resultVp?.draw();
    updateResultOverlay();
    renderStereo();
    renderStereoPipeline();
    // The dock's summary and colour bar describe the frame on screen, so they
    // follow it: a legend left over from the previous frame is a scale that
    // does not match the picture next to it.
    renderStats();
    renderLegend();
  } catch (e) {
    state.cloud = null;
    state.cloudBounds = null;
    state.resultVp?.draw();
  }
}

/**
 * Fetch the cloud the backend still holds for the frame on screen.
 *
 * A run is not repeated when the window comes back to the tab: the backend keeps
 * the last batch, and re-running would take a second and produce the same
 * points. This is what makes the 3D tab show something after a page reload into
 * an already-reconstructed session.
 *
 * The frame index is passed, not implied: a batch that was cancelled early has
 * gaps, so "the last frame" and "the frame the timeline is showing" are not
 * always the same one.
 */
async function restoreCloud() {
  if (!TAURI) return;
  let cloud;
  try {
    cloud = await invoke('stereo_cloud', { frame: state.stereoFrameIndex ?? null });
  } catch (e) {
    log('warn', 'hicorr_stereo', `读取点云失败：${e}`);
    return;
  }
  if (!cloud?.points?.length) return;
  state.cloud = cloud;
  state.cloudBounds = boundsOf(cloud.points);
  if (!state.rampStops?.length) {
    try { state.rampStops = await invoke('map_ramp', { steps: 12 }); } catch (e) { /* default */ }
  }
  state.resultVp?.setExtent(
    Math.max(state.cloudBounds.w, 1e-3),
    Math.max(state.cloudBounds.h, 1e-3),
  );
  state.resultVp?.draw();
  updateResultOverlay();
}

/** Put the result viewport on `name`, the way a tab click would. */
function setResultView(name) {
  selectResultTab(name);
}

/**
 * The tabs the result viewport offers, by stage.
 *
 * A calibration session has nothing to put in a cloud map and a speckle session
 * has nothing to put in a detection view, so the strip follows what is actually
 * loaded rather than offering five tabs that all say "nothing yet". This is the
 * one place that decides; `setStage` rebuilds the buttons from it.
 */
const RESULT_TABS = {
  board:
    '<rect x="3.5" y="3.5" width="17" height="17" rx="1.5"/>' +
    '<circle cx="8" cy="8" r="1.4"/><circle cx="12" cy="8" r="1.4"/><circle cx="16" cy="8" r="1.4"/>' +
    '<circle cx="8" cy="12" r="1.4"/><circle cx="12" cy="12" r="1.4"/><circle cx="16" cy="12" r="1.4"/>' +
    '<circle cx="8" cy="16" r="1.4"/><circle cx="12" cy="16" r="1.4"/><circle cx="16" cy="16" r="1.4"/>',
  // The 2D strip. `r3d` is not in it: a 2D run produces no third coordinate, and
  // offering the tab anyway is how a window ends up with a "3D 点云" that says
  // "尚无三维点云" in a project that can never have one.
  speckle: [
    ['rmap', '云图', ''],
    ['rvec', '矢量', '每个 POI 一支箭头'],
    ['rprof', '剖面', '在图上拉一条线，读沿线的值'],
    ['rcurve', '曲线', '选中点的值随帧变化'],
  ],
  // The 3D strip. The map, the vector field and the profile are 2D renderings of
  // a 2D raster, and a 3D run has neither -- its result is a cloud, so the cloud
  // carries the colouring, and the series is the one 2D-shaped view that still
  // means something.
  stereo: [
    ['r3d', '3D 点云', '可旋转的三维视图，按所选变量上色'],
    ['rmap', '云图', '正对试件的平面视图，与 2D 的云图同一个色标'],
    ['rcurve', '曲线', '选中点的位移随帧变化'],
  ],
  calib: [
    ['rcalib', '标定结果', '板面、内参、每个位姿的重投影误差'],
  ],
};

/** Which stage the window is in: `'speckle'` or `'calib'`. */
function setStage(stage) {
  state.stage = stage;
  const tabs =
    stage === 'speckle'
      ? RESULT_TABS[state.kind === 'stereo' ? 'stereo' : 'speckle']
      : (RESULT_TABS[stage] ?? RESULT_TABS.speckle);
  // The tabs container, not the first `span` in the header: that one is the
  // viewport's title, and writing the strip into it left the stage's buttons in
  // the title's place and the boot-time five in their own -- two strips in one
  // header, half of them for a stage the window is not in.
  const strip = $('#result-tabs');
  if (strip) {
    strip.innerHTML = tabs
      .map(
        ([key, label, hint]) =>
          `<button class="tab" data-r="${key}"${hint ? ` title="${esc(hint)}"` : ''}>${esc(label)}</button>`,
      )
      .join('');
  }
  selectResultTab(tabs[0][0]);
}

/** Put the result viewport on `name`, the way a tab click would. */
function selectResultTab(name) {
  if (!name) return;
  state.resultView = name;
  $$('#vp-result .vphead .tab').forEach((t) =>
    t.classList.toggle('active', t.dataset.r === name),
  );
  if (state.resultVp) {
    state.resultVp.mode = name === 'rprof' ? 'line' : 'pan';
    state.resultVp.cv.style.cursor = name === 'rprof' ? 'crosshair' : '';
  }
  if (name === 'rcurve') (state.kind === 'stereo' ? refreshCurve3d() : refreshCurve());
  if (name === 'r3d' && !state.cloud) restoreCloud();
  // The extent follows the tab. A cloud is in millimetres; a per-camera map is
  // in that camera's pixels, and drawing one in the other's units puts it in
  // the wrong place at the wrong size.
  if (state.kind === 'stereo' && state.resultVp) {
    const size = state.sequence;
    if (name === 'rmap' && size?.width) {
      state.resultVp.setExtent(size.width, size.height);
      refreshMap();
    } else if (name === 'r3d' && state.cloudBounds) {
      state.resultVp.setExtent(
        Math.max(state.cloudBounds.w, 1e-3),
        Math.max(state.cloudBounds.h, 1e-3),
      );
    }
  }
  state.resultVp?.draw();
  updateResultOverlay();
}

/** The bounding box of a cloud, in millimetres. */
function boundsOf(points) {
  if (!points?.length) return { x0: 0, y0: 0, x1: 0, y1: 0, z0: 0, z1: 0, w: 1, h: 1 };
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  // The 3D view needs all three extents; the 2D extent only ever read `w`/`h`.
  let z0 = Infinity, z1 = -Infinity;
  for (const p of points) {
    const [x, y, z] = p;
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
    if (z < z0) z0 = z;
    if (z > z1) z1 = z;
  }
  return { x0, y0, x1, y1, z0, z1, w: x1 - x0, h: y1 - y0 };
}

/** A colour from the same ramp the map's legend uses. */
function rampColour(t) {
  const stops = state.rampStops;
  if (!stops?.length) return '#e8c547';
  const i = Math.round(Math.max(0, Math.min(1, t)) * (stops.length - 1));
  return stops[i];
}

/**
 * The 3D view: the reconstructed points, coloured by depth.
 *
 * An orthographic projection down the target's own z, which is what a depth map
 * *is*. A perspective view would need a camera the user has to place, and the
 * question this view answers -- is the surface flat, where is it bending -- is
 * answered better by looking straight at it and reading the colour.
 */
/**
 * The columns a 3D cloud can be coloured by.
 *
 * `points` is `[x, y, z, zncc, u, v, w]`. Depth alone is the least interesting
 * of the five measurements in it: the test was run for `u`, `v` and `w`, and a
 * cloud coloured only by `z` shows the shape of the specimen and none of what it
 * did.
 */
const CLOUD_VARIABLES = [
  // `column === null` marks a quantity derived from the record rather than
  // stored in it; see `cloudValue`.
  ['magnitude', '总位移 |d|', null, 'mm'],
  ['u', 'u 位移', 4, 'mm'],
  ['v', 'v 位移', 5, 'mm'],
  ['w', 'w 位移', 6, 'mm'],
  // The strain stage's own output, one component: the major in-plane principal
  // strain, which is the same number the header summarises as p05…p95. `NaN`
  // when the run had no strain stage, and `cloudChannel` then leaves the ramp
  // at a single colour rather than drawing a field of zeroes nobody measured.
  ['e1', '主应变 ε1', 7, ''],
  ['zncc', 'ZNCC', 3, ''],
];

/**
 * One cloud record's value for a variable, or `NaN`.
 *
 * The record is `[x, y, z, zncc, u, v, w]`. Depth used to be the first entry in
 * the picker and it is the least interesting of the five measurements in there:
 * the test was run for `u`, `v` and `w`, and the length of that vector is the
 * one number that answers "how far did this point move" without needing two
 * maps side by side. It is computed here rather than carried as an eighth
 * column because it is exactly the length of columns 4..6 -- a stored copy
 * could only disagree with them.
 */
function cloudValue(p, column) {
  if (column === null) {
    const [u, v, w] = [p[4], p[5], p[6]];
    return Number.isFinite(u) && Number.isFinite(v) && Number.isFinite(w)
      ? Math.hypot(u, v, w)
      : NaN;
  }
  return p[column];
}

/**
 * How one cloud variable's values are written: the factor and the unit.
 *
 * One function for the canvas colour bar and the dock legend, because they were
 * two and they disagreed. The canvas switched to micrometres when the whole
 * field was under a millimetre; the dock kept millimetres. The same field was
 * therefore labelled "10.0 µm" beside the picture and "0.01 mm" below it, a few
 * hundred pixels apart, and neither was wrong on its own -- which is exactly how
 * that kind of disagreement survives.
 *
 * Strain gets microstrain for the same reason the header reports it that way: a
 * strain of 1e-4 written as "0.0001" is a number nobody can compare at a glance.
 */
function cloudUnits(key, min, max) {
  const spec = CLOUD_VARIABLES.find((v) => v[0] === key) ?? CLOUD_VARIABLES[0];
  const unit = spec[3] ?? '';
  if (key === 'e1') {
    return { factor: 1e6, suffix: ' µε', digits: 0 };
  }
  if (unit === 'mm' && Math.abs(min) < 1 && Math.abs(max) < 1) {
    return { factor: 1e3, suffix: ' µm', digits: 1 };
  }
  return { factor: 1, suffix: unit ? ` ${unit}` : '', digits: 3 };
}

/** The column and range the cloud is drawn with. */
function cloudChannel() {
  const spec = CLOUD_VARIABLES.find(([key]) => key === state.cloudVariable) ?? CLOUD_VARIABLES[0];
  const column = spec[2];
  let min = Infinity;
  let max = -Infinity;
  for (const p of state.cloud?.points ?? []) {
    const v = cloudValue(p, column);
    if (!Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  // `empty` is not the same as a zero range. A strain column is `NaN` for a run
  // that had no strain stage, and drawing that as a flat ramp at zero would be
  // a picture of a measurement nobody made.
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return { spec, column, min: 0, max: 0, empty: true };
  }
  if (max - min < 1e-9) return { spec, column, min, max: min + 1e-9, empty: false };
  return { spec, column, min, max, empty: false };
}

/**
 * Drag to orbit, wheel to zoom, and only while the result viewport is showing a
 * cloud.
 *
 * Capture phase, and `stopPropagation`, because the viewport underneath binds
 * its own pointer handlers for panning a 2D image. In a 3D view a drag means
 * "turn the specimen", and letting both handlers see it would pan and rotate at
 * once.
 */
function wireCloudOrbit() {
  const cv = $('#cv-result');
  if (!cv) return;
  const active = () => state.resultView === 'r3d' && (state.cloud?.points?.length ?? 0) > 0;
  let dragging = false;
  let lastX = 0;
  let lastY = 0;

  cv.addEventListener(
    'pointerdown',
    (event) => {
      if (!active() || event.button !== 0) return;
      dragging = true;
      lastX = event.clientX;
      lastY = event.clientY;
      cv.setPointerCapture(event.pointerId);
      event.stopPropagation();
    },
    true,
  );
  cv.addEventListener(
    'pointermove',
    (event) => {
      if (!dragging) return;
      const v = state.cloudView;
      v.yaw += (event.clientX - lastX) * 0.01;
      // Clamped just short of edge-on: past that the surface degenerates to a
      // line and the view stops saying anything.
      v.pitch = Math.max(-1.45, Math.min(1.45, v.pitch + (event.clientY - lastY) * 0.01));
      lastX = event.clientX;
      lastY = event.clientY;
      state.resultVp?.draw();
      event.stopPropagation();
    },
    true,
  );
  const end = (event) => {
    if (!dragging) return;
    dragging = false;
    cv.releasePointerCapture?.(event.pointerId);
    event.stopPropagation();
  };
  cv.addEventListener('pointerup', end, true);
  cv.addEventListener('pointercancel', end, true);
  cv.addEventListener(
    'wheel',
    (event) => {
      if (!active()) return;
      state.cloudView.zoom = Math.max(0.2, Math.min(8, state.cloudView.zoom * (event.deltaY > 0 ? 0.9 : 1.1)));
      state.resultVp?.draw();
      event.preventDefault();
      event.stopPropagation();
    },
    { capture: true, passive: false },
  );
}

/**
 * The 3D camera.
 *
 * The cloud is a surface in millimetres and the old renderer dropped one of its
 * three coordinates -- it plotted `x` and `y` and coloured by `z`, which is a
 * plan view, and a plan view of a flat plate is indistinguishable from a 2D
 * measurement. `z` spans ten millimetres against sixty of `x`, so the plate is
 * thin, but it is not flat and the render has to show that.
 *
 * Orthographic, not perspective: at a 190 mm standoff with a 60 mm field the
 * perspective divide changes lengths by a few per cent, and a metrology view
 * should not foreshorten what it is measuring.
 */
function cloudCamera() {
  // The 云图 tab is the same cloud seen straight on. A 3D measurement still
  // wants the flat picture an operator reads a field from, and forcing the camera
  // here rather than keeping a second renderer is what makes the two tabs agree
  // about every colour.
  if (state.resultView === 'rmap') return { yaw: 0, pitch: 0, zoom: 1 };
  const v = state.cloudView;
  return { yaw: v.yaw, pitch: v.pitch, zoom: v.zoom };
}

/** Rotate a point into camera space: `x` right, `y` down, `z` towards the eye. */
function rotateInto(x, y, z, cam) {
  const cy = Math.cos(cam.yaw);
  const sy = Math.sin(cam.yaw);
  const cp = Math.cos(cam.pitch);
  const sp = Math.sin(cam.pitch);
  // Yaw about the vertical, then pitch about the horizontal.
  const x1 = x * cy + z * sy;
  const z1 = -x * sy + z * cy;
  const y2 = y * cp - z1 * sp;
  const z2 = y * sp + z1 * cp;
  return [x1, y2, z2];
}

function drawCloudLayer(ctx, vp) {
  const cloud = state.cloud;
  if (!cloud?.points?.length) {
    ctx.font = '12px system-ui, sans-serif';
    ctx.fillStyle = cssVar('--muted');
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('尚无三维点云', vp.width / 2, vp.height / 2);
    return;
  }
  const b = state.cloudBounds ?? boundsOf(cloud.points);
  const cam = cloudCamera();
  const { column, min, max, empty } = cloudChannel();
  const span = max - min;

  // Centre on the cloud, rotate, then fit what is left.
  const cx = (b.x0 + b.x1) / 2;
  const cy = (b.y0 + b.y1) / 2;
  const cz = (b.z0 + b.z1) / 2;
  let ex = 0;
  let ey = 0;
  for (const p of cloud.points) {
    const [x, y] = rotateInto(p[0] - cx, p[1] - cy, p[2] - cz, cam);
    ex = Math.max(ex, Math.abs(x));
    ey = Math.max(ey, Math.abs(y));
  }
  const fit = Math.min(vp.width / Math.max(2 * ex, 1e-6), vp.height / Math.max(2 * ey, 1e-6));
  const scale = fit * 0.9 * cam.zoom;
  const ox = vp.width / 2;
  const oy = vp.height / 2;

  // Painter's algorithm: far points first, so the near ones cover them. Depth is
  // the rotated `z`, which points at the eye.
  const order = new Array(cloud.points.length);
  const depth = new Float32Array(cloud.points.length);
  for (let i = 0; i < cloud.points.length; i += 1) {
    const p = cloud.points[i];
    const [x, y, z] = rotateInto(p[0] - cx, p[1] - cy, p[2] - cz, cam);
    order[i] = i;
    depth[i] = z;
    p.__sx = ox + x * scale;
    p.__sy = oy + y * scale;
  }
  order.sort((i, j) => depth[i] - depth[j]);

  const radius = scale > 30 ? 2 : 1.4;
  for (const i of order) {
    const p = cloud.points[i];
    const v = cloudValue(p, column);
    ctx.fillStyle = empty
      ? cssVar('--muted')
      : rampColour(Number.isFinite(v) ? (v - min) / span : 0);
    ctx.fillRect(p.__sx - radius / 2, p.__sy - radius / 2, radius, radius);
  }
  drawCloudBar(ctx, vp);
  drawCloudFrame(ctx, vp, { cam, scale, ox, oy, cx, cy, cz }, b);
}

/**
 * A "nice" tick step: 1, 2 or 5 times a power of ten.
 *
 * The alternative -- dividing the span into a fixed number of parts -- labels a
 * surface 41.7 mm wide with ticks at 8.34, 16.68, 25.02. A person reading a
 * scale wants 0, 10, 20.
 */
function tickStep(span, target) {
  const raw = span / Math.max(target, 1);
  if (!(raw > 0)) return 1;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / magnitude;
  const step = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10;
  return step * magnitude;
}

/**
 * The frame the cloud sits in: its bounding box, and three axes with ticks.
 *
 * A cloud with no axes is a picture of a shape. The question a 3D-DIC result
 * answers is "where is this surface, and how big is it" -- and neither has a
 * number without a scale on the picture. The box is the extent of the
 * *measurement*, which is the ROI, so its size is a fact about the run rather
 * than about the image.
 */
function drawCloudFrame(ctx, vp, view, b) {
  const { cam, scale, ox, oy, cx, cy, cz } = view;
  const at = (x, y, z) => {
    const [rx, ry] = rotateInto(x - cx, y - cy, z - cz, cam);
    return [ox + rx * scale, oy + ry * scale];
  };
  const corner = (i) =>
    at(i & 1 ? b.x1 : b.x0, i & 2 ? b.y1 : b.y0, i & 4 ? b.z1 : b.z0);

  ctx.save();
  ctx.setLineDash([]);

  // The box: twelve edges, one path, so a rotation does not leave half of them
  // stroked with a stale colour.
  ctx.strokeStyle = cssVar('--border');
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (const [i, j] of [
    [0, 1], [2, 3], [4, 5], [6, 7],
    [0, 2], [1, 3], [4, 6], [5, 7],
    [0, 4], [1, 5], [2, 6], [3, 7],
  ]) {
    const [ax, ay] = corner(i);
    const [bx, by] = corner(j);
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
  }
  ctx.stroke();

  // Three axes along the box's near edges, with ticks in millimetres.
  const axes = [
    ['x', b.x0, b.x1, (t) => at(t, b.y0, b.z0)],
    ['y', b.y0, b.y1, (t) => at(b.x0, t, b.z0)],
    ['z', b.z0, b.z1, (t) => at(b.x0, b.y0, t)],
  ];
  ctx.font = '10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  for (const [name, lo, hi, project] of axes) {
    const span = hi - lo;
    if (!(span > 1e-6)) continue;
    ctx.strokeStyle = cssVar('--muted');
    ctx.beginPath();
    const [sx, sy] = project(lo);
    const [ex, ey] = project(hi);
    ctx.moveTo(sx, sy);
    ctx.lineTo(ex, ey);
    ctx.stroke();

    const step = tickStep(span, 4);
    const first = Math.ceil(lo / step) * step;
    ctx.fillStyle = cssVar('--muted');
    for (let t = first; t <= hi + 1e-6; t += step) {
      const [px, py] = project(t);
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px + 4, py);
      ctx.stroke();
      ctx.fillText(fmtNum(t, step < 1 ? 2 : step < 10 ? 1 : 0), px + 7, py);
    }
    // The axis name once, at the far end, in the accent colour so it reads as
    // a label rather than as another tick.
    const [nx, ny] = project(hi);
    ctx.fillStyle = cssVar('--accent');
    ctx.fillText(name, nx + 7, ny - 12);
  }
  ctx.restore();
}

/** The colour bar for the cloud, in the same place the 2D map's sits. */
function drawCloudBar(ctx, vp) {
  const stops = state.rampStops;
  if (!stops?.length || !state.layers.map) return;
  const { spec, min, max, empty } = cloudChannel();

  const w = 14;
  const h = Math.max(90, Math.min(vp.height * 0.58, 320));
  const x = vp.width - w - 26;
  const y = (vp.height - h) / 2;

  const gradient = ctx.createLinearGradient(0, y + h, 0, y);
  stops.forEach((colour, i) => gradient.addColorStop(i / Math.max(1, stops.length - 1), colour));
  ctx.fillStyle = gradient;
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = cssVar('--border');
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

  ctx.font = '10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'right';
  ctx.fillStyle = cssVar('--muted');
  const { factor, suffix, digits } = cloudUnits(spec[0], min, max);
  const top = empty ? '—' : fmtNum(max * factor, digits) + suffix;
  const bottom = empty ? '—' : fmtNum(min * factor, digits) + suffix;
  ctx.fillText(top, x - 5, y + 5);
  ctx.fillText(bottom, x - 5, y + h - 5);
  ctx.fillText(spec[1], x - 5, y + h / 2);
}

/**
 * The right dock's 散斑 page: what is loaded, and the two buttons that load it.
 *
 * It reads the same state the viewports do, so a folder that failed to open
 * cannot show a frame count in one place and nothing in another.
 */
/* ======================== the speckle tree (left dock) ====================== */

/**
 * The left dock's 散斑 tab: every imported speckle pair is a node, and under
 * each node the correlation runs that were pointed at it.
 *
 * This is the memory the workflow needs: the user solves a calibration, runs
 * this pair, imports another pair, runs that too -- and still wants to get
 * back to the first one's numbers. The right dock shows only what is in force;
 * the tree shows everything the session has seen.
 */
function renderSpeckleTree() {
  const box = $('#spk-tree');
  if (!box) return;
  // Bumped on every rebuild, like `treeGen`: a chunked frame listing under a
  // node stops when this moves on.
  const generation = ++state.spkGen;
  box.replaceChildren();
  // The frame rows are this tab's only while the session holds a specimen. A
  // calibration's poses are the 标定 tab's, and clearing the table here would
  // strip the highlight from rows this renderer does not own.
  const ownsFrames = state.sequenceRole === 'speckle' && !!state.sequence;
  if (ownsFrames) resetTreeRows();
  if (!state.speckles.length) {
    const empty = el('div', 'l2', '还没有散斑序列。工具栏「散斑」导入一对文件夹。');
    empty.title = '左、右两个文件夹各选一次，按序号配对';
    box.appendChild(empty);
    return;
  }
  state.speckles.forEach((s, i) => box.appendChild(speckleNode(s, i, generation)));
}

/**
 * One speckle sequence's subtree.
 *
 * The head line switches the session to this pair; each run row puts that
 * run's numbers back on screen. Runs are the session's in-memory history --
 * a run restored from a project lands here the same way, but a closed window
 * takes them with it; what survives on disk is the project's sidecar, and the
 * tree is about this session's work.
 */
function speckleNode(s, index, generation = state.spkGen) {
  const frag = document.createDocumentFragment();
  const active = state.speckleActive === index;
  const head = el('div', `l2 node${active ? ' sel' : ''}`,
    `<span class="nm">${active ? '▾' : '▸'} 散斑 #${index + 1} · ${esc(s.label)}</span>` +
    `<span class="n">${fmtInt(s.frames)} 帧${s.second ? '' : ' · 单目'}</span>`);
  head.title = `左 ${s.dir}\n右 ${s.second ?? '—'}\n点击：在视口打开这对序列`;
  head.onclick = () => activateSpeckle(index);
  frag.appendChild(head);

  // The frames of the pair the session is showing. They live here rather than
  // in the 标定 tab because they are the specimen's frames: stepping through
  // them is what the DIC half of the job does, and the pose list next door is
  // the target's.
  if (active && state.sequenceRole === 'speckle' && state.sequence) {
    const seq = el('div', 'l3 branch',
      `${s.framesOpen ? '▾' : '▸'} 图像序列 (${fmtInt(state.sequence.frames.length)} 帧)`);
    seq.onclick = () => { s.framesOpen = !s.framesOpen; renderSpeckleTree(); };
    frag.appendChild(seq);
    if (s.framesOpen) {
      const holder = el('div');
      frag.appendChild(holder);
      listFrames(holder, generation, () => state.spkGen);
    }
  }

  if (!s.runs.length) {
    frag.appendChild(el('div', 'l3', '还没有计算。设置 ROI 与参数后按 F9。'));
    return frag;
  }
  s.runs.forEach((run, k) => {
    const row = el('div', 'l3 node',
      `<span class="nm">计算 ${k + 1} · ${run.when}</span>` +
      `<span class="n">${fmtInt(run.frames)} 帧${run.cancelled ? ' · 停止' : ''}${state.batch === run.report ? ' · 当前' : ''}</span>`);
    row.title = `计算 ${k + 1}：${fmtInt(run.frames)} 帧 · ` +
      `${fmtNum(run.report?.total_ms ?? 0, 0)} ms${run.cancelled ? '（手动停止）' : ''}\n` +
      '点击：把这次计算的结果放回结果视口与时间轴';
    row.onclick = () => {
      state.batch = run.report;
      renderTimeline();
      showResultFor(state.frame);
      renderSpeckleTree();
    };
    frag.appendChild(row);
  });
  return frag;
}

/**
 * Show a speckle pair in the viewports.
 *
 * Reopening runs through the same `open_stereo` the import used, so the
 * pairing the viewports show is always the pairing the backend holds --
 * the tree never remembers a second copy of the frames.
 */
async function activateSpeckle(index) {
  const s = state.speckles[index];
  if (!s || !TAURI) return;
  try {
    const infos = await invoke('open_stereo', { first: s.dir, second: s.second });
    if (!requireStereo('打开散斑序列')) return;
    state.rightSequence = infos[1] ?? null;
    await adoptSequence(infos[0]);
    setWorkflow('speckle');
    setStage('speckle');
  } catch (e) {
    log('warn', 'hicorr_io', `散斑 #${index + 1} 没能载入：${e}`);
    toast(String(e), 'err');
  }
}

/**
 * Remember an imported speckle pair.
 *
 * Importing the same pair again returns the same node with a fresh frame
 * count, not a second node -- the identity is the folder pair, not the import
 * event. The new node becomes active: the next F9 belongs to what the user
 * just put on screen.
 */
function registerSpeckle({ dir, second, frames }) {
  if (!dir) return null;
  const label = String(dir).replace(/[\\/]+$/, '').split(/[\\/]/).pop() || dir;
  let s = state.speckles.find((x) => x.dir === dir && (x.second ?? null) === (second ?? null));
  if (s) {
    s.frames = frames ?? s.frames;
  } else {
    s = { dir, second: second ?? null, label, frames: frames ?? 0, when: nowStamp(), runs: [], framesOpen: false };
    state.speckles.push(s);
  }
  state.speckleActive = state.speckles.indexOf(s);
  state.spkGen += 1;
  renderSpeckleTree();
  return s;
}

/** The wall-clock tag on a run row. */
function nowStamp() {
  const d = new Date();
  const two = (n) => String(n).padStart(2, '0');
  return `${two(d.getHours())}:${two(d.getMinutes())}`;
}

/**
 * Attach a finished correlation run to the speckle it belongs to.
 *
 * Both run completions and a project's restored sidecar come through here:
 * the run shows up under the active speckle's node, and the tree opens that
 * node's runs the first time so the finished work is visible without a hunt.
 */
function adoptRun(report) {
  if (!report) return;
  const s = state.speckles[state.speckleActive];
  if (!s) return;
  s.runs.push({ report, when: nowStamp(), frames: report.stats?.length ?? 0, cancelled: !!report.cancelled });
  // Twenty runs of context, not unbounded: the tree is a working memory, and
  // a list that never forgets stops being readable.
  if (s.runs.length > 20) s.runs.shift();
  renderSpeckleTree();
}

/**
 * The 3D pipeline's own state, in the right dock.
 *
 * A stereo sequence measures the correspondence between the cameras once, at
 * the reference, and then tracks each camera's own image sequence. Everything
 * expensive that used to happen per frame -- the epipolar search against the
 * deformed pair, and the cross refinement that followed it -- is gone, and what
 * is left is two 2D tracks and a triangulation.
 *
 * This panel exists so that claim is checkable on the user's own data rather
 * than taken on trust. It shows the one stereo-match cost for the whole run, the
 * number of points that match reconstructed, the displayed frame's epipolar
 * residual, and the frame's three stage rows. A panel showing a single total
 * would leave "it only happened once" untestable.
 */
const STAGE_LABELS = {
  left_track: '左跟踪',
  right_track: '右跟踪',
  triangulation: '三角化',
  strain: '应变',
  fftcc: 'FFT-CC',
  feature: 'SIFT',
};

/** The outlier threshold the panel is showing, or `null` for the backend default. */
function readOutlierSigma() {
  const input = $('#pipe-out');
  if (!input) return null;
  const value = Number.parseFloat(input.value);
  // Zero is meaningful here -- it is the documented way to switch the filter
  // off -- so only a non-number falls back to the default.
  if (!Number.isFinite(value) || value < 0) return null;
  return value;
}

/** The epipolar tolerance the panel is showing, or `null` for the backend default. */
function readTolerance() {
  const input = $('#pipe-tol');
  if (!input) return null;
  const value = Number.parseFloat(input.value);
  if (!Number.isFinite(value) || value <= 0) return null;
  return value;
}

function renderStereoPipeline() {
  const sec = $('#pipe-sec');
  if (!sec) return;
  const batch = state.stereoBatch;
  if (!batch) {
    // Before the first run the section still stands, because the tolerance below
    // it is a *setting*: a control that only appears once there is a result to
    // compare against is a control nobody can use.
    const badge = $('#pipe-badge');
    if (badge) {
      badge.textContent = '待运行';
      badge.classList.remove('ok');
    }
    for (const id of ['pipe-ref', 'pipe-refpts', 'pipe-epi', 'pipe-stages']) {
      const node = $(`#${id}`);
      if (node) node.textContent = '—';
    }
    return;
  }

  const badge = $('#pipe-badge');
  if (badge) {
    // The state the architecture is named for. "参考帧一次" is not a slogan
    // here: the number below it is the cost that used to be paid per frame.
    badge.textContent = batch.cancelled ? '已停止' : '参考帧一次';
    badge.classList.toggle('ok', !batch.cancelled);
  }

  const ref = $('#pipe-ref');
  if (ref) {
    ref.textContent = `${fmtNum(batch.reference_ms, 0)} ms · 第 ${batch.reference} 帧`;
  }

  const refpts = $('#pipe-refpts');
  if (refpts) {
    // The ceiling on every frame that follows: a point with no reference
    // position has nothing to be displaced from, so no tracker recovers it. A
    // low number here is a calibration problem, not a tracking problem, and the
    // ratio is the only place that shows before the per-frame counts do.
    // The lattice, not the first frame's count: a cancelled run has no first
    // frame, and a first frame that lost points is not the ceiling either --
    // the reference reconstruction is measured once, before any frame runs.
    const total = batch.points ?? 0;
    const kept = batch.reference_reconstructed ?? 0;
    const pct = total ? (kept / total) * 100 : 0;
    refpts.textContent = total
      ? `${fmtInt(kept)} / ${fmtInt(total)} (${fmtNum(pct, 0)}%)`
      : '—';
  }

  const stats = batch.stats ?? [];
  const stat = stats.find((s) => s.target === state.stereoFrameIndex) ?? stats[stats.length - 1];

  const epi = $('#pipe-epi');
  if (epi) {
    // The one live health number: it is the calibration's error plus the
    // tracking's, and it does not care how good the speckle looks. A value that
    // drifts up is the correspondence leaving the calibrated volume, which shows
    // here before it shows in the point count.
    epi.textContent = stat && Number.isFinite(stat.epipolar_rms)
      ? `${fmtNum(stat.epipolar_rms, 3)} px`
      : '—';
  }

  const stages = $('#pipe-stages');
  if (stages) {
    const rows = stat?.stages ?? [];
    stages.textContent = rows.length
      ? rows
          .map(([name, ms]) => `${STAGE_LABELS[name] ?? name} ${fmtNum(ms, 1)}`)
          .join(' · ') + ' ms'
      : '—';
  }

  const note = $('#pipe-note');
  if (note && stat) {
    // Which epoch the displayed frame belongs to. After a re-reference the frame
    // is measured against a later one, and a reader comparing two frames' `u`
    // without knowing that would read a step where there was only a new origin.
    note.textContent = stat.reference_frame === batch.reference
      ? '整段序列只做一次左右稠密匹配；之后每帧是两次独立 2D 跟踪加三角化。'
      : `本帧测于第 ${stat.reference_frame} 帧（已换参考）；位移仍从第 ${batch.reference} 帧算起。`;
  }
}

function renderSpecklePanel() {
  if (!TAURI) return;
  const first = state.sequence;
  const second = state.rightSequence;
  // The section describes whichever images are loaded, and calling a folder of
  // target poses "散斑图像" is the same mix-up the two trees just stopped
  // making. The button below follows: picking images for the job on screen.
  const calib = state.sequenceRole === 'calib';
  const title = $('#spk-title');
  if (title) title.textContent = calib ? '标定图像' : '散斑图像';
  const importBtn = $('#spk-import');
  if (importBtn) importBtn.textContent = calib ? '选择标定图像…' : '导入散斑图像…';
  const left = $('#spk-left');
  if (left) left.textContent = first?.dir ?? '—';
  const right = $('#spk-right');
  if (right) right.textContent = second?.dir ?? '—';
  const frames = $('#spk-frames');
  if (frames) frames.textContent = first ? `${first.frames.length} ${calib ? '对' : '帧'}` : '—';
  const badge = $('#spk-badge');
  if (badge) {
    badge.textContent = first ? (second ? '双目就绪' : '仅左相机') : '未加载';
    badge.classList.toggle('ok', !!first && !!second);
  }
  const s = state.stereo;
  const calBadge = $('#cal-badge');
  if (calBadge) {
    calBadge.textContent = s ? '已标定' : '未标定';
    calBadge.classList.toggle('ok', !!s);
  }
  const board = $('#spk-board');
  if (board) board.textContent = describeBoard(state.board);
  const poses = $('#spk-poses');
  if (poses) poses.textContent = s ? `${s.used} 用 / ${s.failed} 剔除` : '—';
  const rms = $('#spk-rms');
  if (rms) rms.textContent = s ? `${fmtNum(s.rms, 3)} px` : '—';
  const base = $('#spk-base');
  if (base) base.textContent = s ? `${fmtNum(s.baseline, 2)} mm` : '—';
  // The 3D pipeline's section describes the run, not the images, but it lives in
  // the same dock and has to be redrawn whenever the dock is -- otherwise a
  // session that opens with a stored batch shows the previous run's numbers.
  renderStereoPipeline();
}

/** The right dock's buttons. */
function wireSpecklePanel() {
  // One button, two jobs: it picks images for whichever half the window is
  // showing. A calibration session has its own import path, and offering
  // "导入散斑图像" over a folder of target poses is a mislabel, not a shortcut.
  $('#spk-import')?.addEventListener('click',
    () => (state.sequenceRole === 'calib' ? calibImages() : openStereo()));
  $('#cal-board')?.addEventListener('click', () => boardDialog());
  $('#cal-images')?.addEventListener('click', () => calibImages());
  $('#cal-run')?.addEventListener('click', () => stereoCalibrate());
  $('#cal-view')?.addEventListener('click', async () => {
    if (!state.calib) await refreshCalibReport();
    if (!state.calib) {
      toast('还没有标定结果', 'err');
      return;
    }
    setStage('calib');
    selectResultTab('rcalib');
  });
}

/** What the 3D side currently knows, in the log. */
function renderStereo() {
  renderSpecklePanel();
  if (!state.stereo) return;
  const s = state.stereo;
  log('info', 'hicorr_stereo',
    `在用的标定：${s.used} 位姿 · rms ${fmtNum(s.rms, 3)} px · fx ${fmtNum(s.fx, 1)} · ` +
    `基线 ${fmtNum(s.baseline, 2)} mm`);
}

/** The result viewport's extra layers, dispatched by the tab in force. */
function drawResultLayer(ctx, vp) {
  // A profile line being dragged is drawn whatever the tab says: the user is
  // in the middle of placing it.
  if (vp.draft?.kind === 'line') {
    drawMapImage(ctx, vp);
    drawProfileLine(ctx, vp, vp.draft, true);
    return;
  }
  switch (state.resultView) {
    case 'rcalib': return drawCalibLayer(ctx, vp);
    case 'r3d': return drawCloudLayer(ctx, vp);
    // One tab name, two renderers: the 2D map is a raster from the correlator and
    // the 3D one is the cloud seen straight on. Dispatching on the mode is what
    // keeps a 2D project's 云图 from being taken over by the cloud renderer.
    case 'rmap':
      return state.kind === 'stereo' ? drawCloudLayer(ctx, vp) : drawMapLayer(ctx, vp);
    case 'rvec': return drawVectorLayer(ctx, vp);
    case 'rprof': return drawProfileLayer(ctx, vp);
    case 'rcurve': return drawCurveLayer(ctx, vp);
    default: return drawMapLayer(ctx, vp);
  }
}

function updateResultOverlay() {
  const vp = state.resultVp;
  if (!vp) return;

  // The 3D view is answered from the cloud, not from a 2D result: a stereo
  // session can reconstruct without ever running the 2D pipeline, and asking
  // for a 2D result first would report "nothing computed" over a picture of
  // two thousand points.
  if (state.resultView === 'rcalib') {
    const report = state.calib;
    vp.info = report
      ? `标定结果 · 板面 ${report.board.rows}×${report.board.cols} · ` +
        `${report.summary.used} 位姿 · rms ${fmtNum(report.summary.rms, 3)} px`
      : '标定结果 · 还没有标定';
    vp.readout(null);
    return;
  }
  if (state.resultView === 'r3d') {
    const cloud = state.cloud;
    vp.info = !cloud || !cloud.points.length
      ? '3D 点云 · 先标定，再「计算 → 3D 序列重建」'
      : `3D 点云 · ${fmtInt(cloud.points.length)} 点 · ` +
        `深度 ${fmtNum(cloud.z_min, 2)} … ${fmtNum(cloud.z_max, 2)} mm · ` +
        `视差 ${cloud.parallax ? fmtNum(cloud.parallax[0], 1) : '—'} px · ` +
        // The one number that says whether the cloud is a surface or a scatter.
        // A flat specimen is the case where a wrong correspondence along the
        // epipolar line is directly visible, so it is reported rather than left
        // for the user to notice.
        (cloud.planarity
          ? `平面度 ${fmtNum(cloud.planarity.rms, 4)} mm（${fmtInt(cloud.planarity.used)} 点` +
            (cloud.planarity.dropped ? `，剔除 ${fmtInt(cloud.planarity.dropped)} 粗差` : '') +
            `）`
          : '平面度 —') +
        // Microstrain, because a strain of 1e-4 read as "0.0001" is a number
        // nobody can compare at a glance.
        (cloud.strain
          ? ` · 主应变 ${fmtNum(cloud.strain.p05 * 1e6, 0)}…${fmtNum(cloud.strain.p95 * 1e6, 0)} µε` +
            `（中位 ${fmtNum(cloud.strain.median * 1e6, 0)}）`
          : '');
    vp.readout(null);
    return;
  }
  if (!state.result) {
    // The stereo views are answered from the cloud, not from a 2D result.
    if (state.kind === 'stereo' && state.resultView === 'rvec') {
      const info = state.vecInfo;
      vp.info = !state.cloud?.points?.length
        ? '矢量 · 先算一帧'
        : !info
          ? '矢量'
          : info.flat
            ? '矢量 · 位移全场为零（参考帧对自身），没有方向可画'
            : `矢量 · 每 ${info.every} 点一支 · 放大 ${fmtNum(info.k, 2)}× · ${fmtInt(info.drawn)} 支`;
      vp.readout(null);
      return;
    }
    if (state.kind === 'stereo' && state.resultView === 'rprof') {
      vp.info = state.profile
        ? '剖面 · 在点云上拉一条线换一条剖面'
        : '剖面 · 在点云上拉一条线';
      vp.readout(null);
      return;
    }
    if (state.kind === 'stereo' && state.resultView === 'rcurve') {
      vp.info = state.curve3d
        ? `曲线 · 第 ${state.curve3d.x.toFixed(0)},${state.curve3d.y.toFixed(0)} 格点 · ` +
          `${state.curve3d.frames.length} 帧 · ${variableLabel()}`
        : '曲线 · 先在 3D 点云上选一个点';
      vp.readout(null);
      return;
    }
    vp.info = '尚无计算结果';
    vp.readout(null);
    return;
  }
  if (state.resultView === 'rvec') {
    const info = state.vecInfo;
    vp.info = !info
      ? '矢量'
      : info.flat
        ? '矢量 · 位移全场为零（参考帧对自身），没有方向可画'
        : `矢量 · 每 ${info.every} 点一支 · 放大 ${fmtNum(info.k, 2)}× · ${fmtInt(info.drawn)} 支`;
    vp.readout(null);
    return;
  }
  if (state.resultView === 'rprof') {
    vp.info = state.profile
      ? '剖面 · 在图上拉一条线换一条剖面'
      : '剖面 · 在图上拉一条线';
    vp.readout(null);
    return;
  }
  if (state.resultView === 'rcurve') {
    vp.info = state.curve
      ? `曲线 · 第 ${state.curve.x.toFixed(0)},${state.curve.y.toFixed(0)} 点 · ` +
        `${state.curve.frames.length} 帧 · ${variableLabel()}`
      : '曲线 · 先在结果表或云图上选一个点';
    vp.readout(null);
    return;
  }
  const info = state.mapInfo;
  const label = VARIABLES.find(([key]) => key === state.variable)?.[1] ?? state.variable;
  vp.info = info
    ? `${label} · ${fmtNum(info.min, 3)} … ${fmtNum(info.max, 3)} · ${state.result.pois.length} 点`
    : `${label} · 云图不可用`;
  vp.readout(null);
}

function renderResults() {
  renderResultTable();
  renderStats();
  renderLegend();
  renderInspector(null);
  renderLayerCount();
  updateResultOverlay();
}

/**
 * Select one POI, from the table or from the map.
 *
 * `index` into `result.pois`, not the object: the table row, the map ring and
 * the inspector then all point at the same thing by the same handle, and a
 * re-run cannot leave two of them talking about a stale copy.
 */
function selectPoi(index) {
  const result = state.result;
  if (!result) return;
  const poi = result.pois[index];
  if (!poi) return;

  state.selectedPoi = index;
  // Both viewports: the ring is drawn on the camera as well as the map, and a
  // selection that only shows on one of them is a selection the user has to
  // hunt for.
  state.left?.draw();
  // The curve is about one point over time, so a new selection is a new curve.
  // Fetched only when that view is on screen: twelve frames is a round trip,
  // six hundred is not something to do for a tab nobody is looking at.
  if (state.resultView === 'rcurve') refreshCurve();
  renderInspector(poi);
  $$('#resulttable tbody tr').forEach((row) => {
    row.classList.toggle('sel', Number(row.dataset.i) === index);
  });
  state.resultVp?.draw();
}

/** The POI nearest to an image-space point, within half a lattice step. */
/**
 * Which POI sits under an image point, or -1.
 *
 * Not `iy * nx + ix` indexing into `pois`: a cropped or holed ROI means the
 * raster has cells nobody measured, so the two indices are different numbers.
 * `state.poiIndex` is the mapping, built once when a frame's result arrives.
 */
function poiAt(point) {
  const result = state.result;
  if (!result) return -1;
  const { x0, y0, step, nx, ny } = result.grid;
  const ix = Math.round((point.x - x0) / step);
  const iy = Math.round((point.y - y0) / step);
  if (ix < 0 || iy < 0 || ix >= nx || iy >= ny) return -1;
  // The nearest cell, with no distance test. A half-step threshold rejects the
  // corner of every cell -- the farthest a click can be from its nearest POI is
  // `step / sqrt(2)`, not `step / 2` -- so clicking the map missed more often
  // than it hit. The grid bounds above are what keeps a click in the margin
  // from selecting the edge POI.
  const index = state.poiIndex?.get(iy * nx + ix);
  return index == null ? -1 : index;
}

/** The cloud point nearest a viewport-space (millimetre) point, or -1.
 *
 * Half the derived pitch is the same "no far corner" argument `poiAt` makes:
 * a click half a pitch from any measured point is a click on the margin, not
 * on a point.
 */
function cloudAt(point) {
  const cloud = state.cloud;
  if (!cloud?.points?.length) return -1;
  const b = state.cloudBounds ?? boundsOf(cloud.points);
  const pitch = Math.sqrt((b.w * b.h) / cloud.points.length);
  let best = -1;
  let bestD = Infinity;
  for (let j = 0; j < cloud.points.length; j += 1) {
    const p = cloud.points[j];
    const d = (p[0] - point.x) * (p[0] - point.x) + (p[1] - point.y) * (p[1] - point.y);
    if (d < bestD) { bestD = d; best = j; }
  }
  return bestD <= (pitch * pitch) / 4 ? best : -1;
}

/** Select a cloud point, from a click on the 3D view.
 *
 * `pos` is a position in `cloud.points`; the *selection* is the lattice index
 * it carries, because that is the identity `stereo_series` and the next
 * frame's cloud both answer to.
 */
function selectPoi3d(pos) {
  const cloud = state.cloud;
  if (!cloud || pos < 0 || pos >= cloud.points.length) return;
  const index = cloud.indices[pos];
  if (index == null) return;
  state.selectedPoi = index;
  if (state.resultView === 'rcurve') refreshCurve3d();
  state.resultVp?.draw();
  updateResultOverlay();
}

/** Raster cell -> index into `state.result.pois`. */
function indexPois(result) {
  const map = new Map();
  if (!result) return map;
  const { x0, y0, step, nx } = result.grid;
  result.pois.forEach((poi, i) => {
    const ix = Math.round((poi.x - x0) / step);
    const iy = Math.round((poi.y - y0) / step);
    map.set(iy * nx + ix, i);
  });
  return map;
}

function renderResultTable() {
  const box = $('#resulttable');
  box.replaceChildren();
  const result = state.result;
  if (!result) {
    box.innerHTML = '<div class="empty">尚无计算结果。</div>';
    return;
  }

  // The strain columns appear only when the batch computed strain. A plan with
  // `strain: None` leaves the POI's strain at zero, and a column of zeroes
  // labelled εxx is a measurement nobody made.
  const strain = state.batch?.has_strain ?? false;

  const table = el('table', 'mini');
  const head = el('thead');
  head.innerHTML = '<tr><th>#</th><th>x</th><th>y</th><th>u (px)</th><th>v (px)</th>' +
    '<th>ZNCC</th><th>iter</th><th>Δp</th>' +
    (strain ? '<th>εxx</th><th>εyy</th><th>εxy</th>' : '') + '</tr>';
  table.appendChild(head);

  const body = el('tbody');
  result.pois.forEach((poi, index) => {
    const row = el('tr');
    row.dataset.i = index;
    row.innerHTML =
      `<td>${index}</td><td>${fmtNum(poi.x, 1)}</td><td>${fmtNum(poi.y, 1)}</td>` +
      `<td>${fmtNum(poi.u, 4)}</td><td>${fmtNum(poi.v, 4)}</td>` +
      `<td>${fmtNum(poi.zncc, 4)}</td><td>${fmtNum(poi.iteration, 0)}</td>` +
      `<td>${poi.convergence.toExponential(1)}</td>` +
      (strain
        ? `<td>${fmtNum(poi.exx, 5)}</td><td>${fmtNum(poi.eyy, 5)}</td><td>${fmtNum(poi.exy, 5)}</td>`
        : '');
    if (!poi.valid) {
      row.classList.add('bad');
      row.title = '未达到有效 ZNCC 阈值';
    }
    row.onclick = () => selectPoi(index);
    body.appendChild(row);
  });
  table.appendChild(body);
  box.appendChild(table);
}

/**
 * The 统计 tab in a 3D session.
 *
 * The 2D tab reads `state.result`, which a stereo run never fills, so this tab
 * used to read 尚无计算结果 over a batch of two hundred frames -- the one page in
 * the window that is supposed to say whether a run is worth exporting at all.
 *
 * It reports what decides that: how much of the lattice the reference kept
 * (the ceiling on every frame), how many points the frames actually held, how
 * far the correspondence sits from the geometry, and how many points the
 * neighbourhood filter removed. The last one is here rather than buried in the
 * log because a run that drops a fifth of its field every frame is saying
 * something about the calibration, and the point count alone cannot say it.
 */
function renderStereoStats(box) {
  const batch = state.stereoBatch;
  if (!batch) {
    box.innerHTML = '<div class="empty">尚无计算结果。</div>';
    return;
  }
  const stats = batch.stats ?? [];
  const lattice = batch.points ?? stats[0]?.pois ?? 0;

  const counts = stats.map((s) => s.valid).filter(Number.isFinite).sort((a, b) => a - b);
  const medianPoints = counts.length ? counts[Math.floor(counts.length / 2)] : 0;
  const fewestPoints = counts.length ? counts[0] : 0;

  const residuals = stats.map((s) => s.epipolar_rms).filter(Number.isFinite);
  const meanResidual = residuals.length
    ? residuals.reduce((a, b) => a + b, 0) / residuals.length
    : NaN;
  const worstResidual = residuals.length ? Math.max(...residuals) : NaN;

  const dropped = stats.reduce((a, s) => a + (s.outliers ?? 0), 0);

  const times = stats.map((s) => s.total_ms).filter(Number.isFinite).sort((a, b) => a - b);
  const medianMs = times.length ? times[Math.floor(times.length / 2)] : 0;
  const slowest = times.length ? times[times.length - 1] : 0;

  const span = stats.length
    ? `${stats.length} 帧 · 第 ${stats[0].target}…${stats[stats.length - 1].target} 帧`
    : '—';
  const kept = lattice ? (batch.reference_reconstructed / lattice) * 100 : 0;

  // The displacement range of the frame on screen, not of the whole batch: a
  // range over every frame would be a range of the test's history, and the
  // operator is looking at one frame.
  const rows = [
    ['参考帧', `第 ${batch.reference} 帧`],
    ['帧数', span],
    [
      '参考态匹配',
      `${fmtNum(batch.reference_ms, 0)} ms · ${fmtInt(batch.reference_reconstructed)} / ` +
        `${fmtInt(lattice)} 点（${fmtNum(kept, 0)}%）`,
    ],
    ['每帧点数', `${fmtInt(medianPoints)} 中位 · ${fmtInt(fewestPoints)} 最少`],
    ['极线残差', `${fmtNum(meanResidual, 3)} 均值 · ${fmtNum(worstResidual, 3)} 最差 px`],
    ['离群剔除', dropped ? `${fmtInt(dropped)} 点（${fmtNum(dropped / Math.max(stats.length, 1), 0)}/帧）` : '0'],
    ['每帧耗时', `${fmtNum(medianMs, 0)} 中位 · ${fmtNum(slowest, 0)} 最慢 ms`],
    ['总耗时', `${(batch.total_ms / 1000).toFixed(1)} s${batch.cancelled ? '（已停止）' : ''}`],
  ];

  const cloud = state.cloud;
  if (cloud?.points?.length) {
    const range = (k) => {
      let lo = Infinity;
      let hi = -Infinity;
      for (const p of cloud.points) {
        const v = p[k];
        if (!Number.isFinite(v)) continue;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      return Number.isFinite(lo) ? `${fmtNum(lo, 3)} … ${fmtNum(hi, 3)}` : '—';
    };
    rows.push([`当前帧 u (${cloud.points.length} 点)`, `${range(4)} mm`]);
    rows.push(['当前帧 v', `${range(5)} mm`]);
    rows.push(['当前帧 w', `${range(6)} mm`]);
    if (cloud.planarity) {
      rows.push([
        '平面度',
        `${fmtNum(cloud.planarity.rms, 4)} mm 均方根` +
          (cloud.planarity.dropped ? ` · 剔除 ${fmtInt(cloud.planarity.dropped)} 点` : ''),
      ]);
    }
    if (cloud.strain) {
      rows.push([
        '主应变 ε1',
        `${fmtNum(cloud.strain.p05 * 1e6, 0)}…${fmtNum(cloud.strain.p95 * 1e6, 0)} µε` +
          `（中位 ${fmtNum(cloud.strain.median * 1e6, 0)}）`,
      ]);
    }
  }

  // The displayed frame's own stage table, which is what the pipeline actually
  // spent its time on. `STAGE_LABELS` is the same map the dock uses.
  const stat = stats.find((s) => s.target === state.stereoFrameIndex) ?? stats[stats.length - 1];
  for (const [name, ms] of stat?.stages ?? []) {
    rows.push([`耗时 · ${STAGE_LABELS[name] ?? name}`, `${fmtNum(ms, 1)} ms`]);
  }

  box.replaceChildren();
  rows.forEach(([label, value]) => {
    const row = el('div', 'kv');
    row.innerHTML = `<b>${esc(label)}</b><i>${esc(value)}</i>`;
    box.appendChild(row);
  });
}

function renderStats() {
  const box = $('#stats');
  if (state.kind === 'stereo') {
    renderStereoStats(box);
    return;
  }
  const result = state.result;
  if (!result) {
    box.innerHTML = '<div class="empty">尚无计算结果。</div>';
    return;
  }

  const total = result.pois.length;
  const pct = total ? (result.valid / total) * 100 : 0;
  const rows = [
    ['POI 总数', fmtInt(total)],
    ['有效点', `${fmtInt(result.valid)} (${fmtNum(pct, 1)}%)`],
    ['平均 ZNCC', fmtNum(result.mean_zncc, 4)],
    ['最小 ZNCC', fmtNum(result.min_zncc, 4)],
    ['位移范围 u', `${fmtNum(result.u_range[0], 3)} … ${fmtNum(result.u_range[1], 3)} px`],
    ['位移范围 v', `${fmtNum(result.v_range[0], 3)} … ${fmtNum(result.v_range[1], 3)} px`],
    ['参考帧 → 目标帧', `${result.reference} → ${result.target}`],
    ['总耗时', `${fmtNum(result.total_ms, 1)} ms`],
    ...result.stages.map((s) => [`耗时 · ${s.stage}`, `${fmtNum(s.ms, 1)} ms`]),
  ];

  box.replaceChildren();
  rows.forEach(([label, value]) => {
    const row = el('div', 'kv');
    row.innerHTML = `<b>${esc(label)}</b><i>${esc(value)}</i>`;
    box.appendChild(row);
  });
}

async function renderLegend() {
  const box = $('#legend');
  if (state.kind === 'stereo') {
    // The 3D legend: the camera the 云图 tab draws in, and the colour bar for
    // whatever the viewport header's variable picker selected.
    //
    // The picker is deliberately *not* repeated here. It was, and it wrote
    // `state.variable` -- the 2D pipeline's field name -- while the cloud is
    // coloured from `state.cloudVariable`. Two controls for one choice, one of
    // them wired to nothing: changing the legend left the picture exactly where
    // it was, and nothing failed.
    box.replaceChildren();
    const cloud = state.cloud;
    if (!cloud?.points?.length) {
      box.innerHTML = '<div class="empty">尚无三维点云。</div>';
      return;
    }
    // Which camera the 云图 tab draws in. Only the map cares, but it lives here
    // because this is where the stereo result's controls are.
    const cameras = el('select');
    cameras.style.cssText = 'width:100%;margin-bottom:6px;background:var(--panel2);' +
      'border:1px solid var(--border);border-radius:5px;padding:4px 8px';
    for (const [value, label] of [[0, '左相机 (view 1)'], [1, '右相机 (view 2)']]) {
      const option = el('option', null, esc(label));
      option.value = String(value);
      if (value === state.mapView) option.selected = true;
      cameras.appendChild(option);
    }
    cameras.onchange = () => {
      state.mapView = Number(cameras.value);
      if (state.resultView === 'rmap') refreshMap();
      else state.resultVp?.draw();
      updateResultOverlay();
    };
    box.appendChild(cameras);

    if (!state.rampStops?.length) {
      try { state.rampStops = await invoke('map_ramp', { steps: 12 }); } catch (e) { /* default */ }
    }
    const stops = state.rampStops ?? ['#000000', '#ffffff'];
    // The scale is the ramp's own range, from the same function the renderer
    // uses. It used to be `cloud.z_min`/`z_max` with the caption "深度 z (mm)",
    // whatever the picker said -- so a picture of `u` came with a depth scale,
    // and the two agreed only when the displacement happened to span what the
    // depth did. A legend that describes a different quantity than its colours
    // is worse than no legend: it is a wrong number in a confident font.
    const channel = cloudChannel();
    const bar = el('div');
    bar.style.cssText = 'height:150px;border:1px solid var(--border);border-radius:4px;' +
      `background:linear-gradient(to top,${stops.join(',')})`;
    box.appendChild(bar);

    const { factor, suffix, digits } = cloudUnits(channel.spec[0], channel.min, channel.max);
    const show = (v) => fmtNum(v * factor, digits);
    const scale = el('div');
    scale.style.cssText = 'display:flex;justify-content:space-between;font-size:11.5px;' +
      'color:var(--muted);font-variant-numeric:tabular-nums;margin-top:4px';
    scale.innerHTML = channel.empty
      ? '<span>无数据</span><span>无数据</span>'
      : `<span>${show(channel.max)}${suffix}</span><span>${show(channel.min)}${suffix}</span>`;
    box.appendChild(scale);

    // `empty` is not a range of zero: it is a column the run never produced --
    // strain on a plan without a strain stage. Saying so is the difference
    // between "this field is flat" and "there is no such field".
    const caption = el('div', 'empty',
      channel.empty ? `${channel.spec[1]}（本次计算没有该量）` : `${channel.spec[1]}${suffix}`);
    caption.style.padding = '4px 0 0';
    box.appendChild(caption);
    return;
  }
  if (!state.result) {
    box.innerHTML = '<div class="empty">尚无计算结果。</div>';
    return;
  }

  box.replaceChildren();

  const picker = el('select');
  picker.style.cssText = 'width:100%;margin-bottom:8px;background:var(--panel2);' +
    'border:1px solid var(--border);border-radius:5px;padding:4px 8px';
  // Strain is offered only when the plan computes it. A dropdown entry that
  // produces "每个格子都没有值" is a control that promises a picture it cannot
  // draw.
  const hasStrain = state.plan?.strain != null;
  const available = VARIABLES.filter(([key]) => hasStrain || !STRAIN_KEYS.has(key));
  if (!available.some(([key]) => key === state.variable)) {
    state.variable = 'u';
  }
  available.forEach(([key, label]) => {
    const option = el('option', null, esc(label));
    option.value = key;
    if (key === state.variable) option.selected = true;
    picker.appendChild(option);
  });
  picker.onchange = async () => {
    state.variable = picker.value;
    await refreshMap();
  };
  box.appendChild(picker);

  let stops;
  try {
    // The ramp comes from the same function that coloured the map, so the bar
    // and the picture cannot disagree about what red means.
    stops = await invoke('map_ramp', { steps: 12 });
  } catch (e) {
    stops = ['#000000', '#ffffff'];
  }
  // Kept for the vertical bar in the viewport: the same stops, so the bar and
  // the legend cannot disagree about what red means.
  state.rampStops = stops;

  const bar = el('div');
  bar.style.cssText = 'height:150px;border:1px solid var(--border);border-radius:4px;' +
    `background:linear-gradient(to top,${stops.join(',')})`;
  box.appendChild(bar);

  const info = state.mapInfo;
  const scale = el('div');
  scale.style.cssText = 'display:flex;justify-content:space-between;font-size:11.5px;' +
    'color:var(--muted);font-variant-numeric:tabular-nums;margin-top:4px';
  scale.innerHTML = info
    ? `<span>${fmtNum(info.max, 3)}</span><span>${fmtNum(info.min, 3)}</span>`
    : '<span>—</span><span>—</span>';
  box.appendChild(scale);

  const name = VARIABLES.find(([key]) => key === state.variable)?.[1] ?? state.variable;
  const caption = el('div', 'empty', esc(name));
  caption.style.padding = '4px 0 0';
  box.appendChild(caption);
}

function renderInspector(poi) {
  const box = $('#inspector');
  if (!poi) {
    box.innerHTML = '<div class="empty">在结果表里点一行，或在云图上点一个 POI，查看它的数值。</div>';
    return;
  }
  const rows = [
    ['位置 x, y', `${fmtNum(poi.x, 2)}, ${fmtNum(poi.y, 2)}`],
    ['u', `${fmtNum(poi.u, 5)} px`],
    ['v', `${fmtNum(poi.v, 5)} px`],
    ['ZNCC', fmtNum(poi.zncc, 5)],
    ['迭代次数', fmtNum(poi.iteration, 0)],
    ['Δp 终值', poi.convergence.toExponential(2)],
    ['状态', poi.valid ? '有效' : '无效'],
  ];
  box.replaceChildren();
  rows.forEach(([label, value], index) => {
    const row = el('div', 'kv');
    if (index === rows.length - 1) {
      row.innerHTML = `<b>${esc(label)}</b><i style="color:${poi.valid ? 'var(--ok)' : 'var(--err)'}">${esc(value)}</i>`;
    } else {
      row.innerHTML = `<b>${esc(label)}</b><i>${esc(value)}</i>`;
    }
    box.appendChild(row);
  });
}

/* ============================ rendering: status bar ============================ */

function setStatusState(kind, text) {
  const dot = { ok: 'var(--ok)', busy: 'var(--warn)', err: 'var(--err)', idle: 'var(--dim)' }[kind] ?? 'var(--dim)';
  $('#sb-state').innerHTML = `<i class="dot" style="background:${dot}"></i>${esc(text)}`;
}

function updateStatus() {
  if (!state.sequence) {
    $('#sb-frames').textContent = '未加载序列';
    $('#sb-points').textContent = 'POI —';
    $('#sb-jobs').textContent = '后台任务 0';
    return;
  }
  const { frames, width, height } = state.sequence;
  // The ROI belongs next to the frame size rather than next to the POI count:
  // both are extents, and the count is about what a run produced while the ROI
  // is about what the next run will cover.
  const roi = state.roi ? ` · ROI ${roiSummary()}` : '';
  $('#sb-frames').textContent = `帧 ${state.frame}/${frames.length - 1} · ${width}×${height}${roi}`;

  const result = state.result;
  $('#sb-points').textContent = result
    ? `POI ${fmtInt(result.pois.length)} · 有效 ${fmtInt(result.valid)}`
    : 'POI —';
  $('#sb-rate').textContent = result
    ? `${result.reference}→${result.target} · ${fmtNum(result.total_ms, 0)} ms`
    : '—';
  $('#sb-jobs').textContent = state.running
    ? `计算中 ${fmtInt(state.runProgress?.done ?? 0)}/${fmtInt(state.runProgress?.total ?? 0)}`
    : state.batch
      ? `已算 ${fmtInt(state.batch.stats.length)} 帧`
      : '后台任务 0';
}

/* ============================ dialogs ============================ */

function openDialog({ title, subtitle, rows = [], buttons = [['关闭', 1]] }) {
  const dlg = $('#dlg');
  dlg.replaceChildren();

  const head = el('header');
  head.appendChild(el('h3', null, esc(title)));
  if (subtitle) head.appendChild(el('p', null, esc(subtitle)));
  dlg.appendChild(head);

  const body = el('div', 'body');
  const group = el('div', 'grp');
  rows.forEach(([label, value]) => {
    const row = el('div', 'f');
    row.appendChild(el('label', null, esc(label)));
    const ctl = el('div', 'ctl');
    ctl.appendChild(el('span', 'ro', esc(value)));
    row.appendChild(ctl);
    group.appendChild(row);
  });
  body.appendChild(group);
  dlg.appendChild(body);

  const footer = el('footer');
  buttons.forEach(([label, primary]) => {
    const b = el('button', 'btn' + (primary ? ' primary' : ''), esc(label));
    b.onclick = () => closeDialog();
    footer.appendChild(b);
  });
  dlg.appendChild(footer);

  $('#scrim').classList.add('on');
}

function closeDialog() {
  $('#scrim').classList.remove('on');
}

/* ---- form dialogs ---- */

/**
 * Read or write a nested value by a dotted path: `'subset_radius.0'`.
 *
 * A path rather than a getter per field, because every row in every tab has to
 * do the same thing and a table of closures is a table to keep in step with the
 * rows.
 */
function pathGet(obj, path) {
  return path.split('.').reduce((node, key) => (node == null ? node : node[key]), obj);
}

function pathSet(obj, path, value) {
  const keys = path.split('.');
  const last = keys.pop();
  const parent = keys.reduce((node, key) => node[key], obj);
  parent[last] = value;
}

/**
 * A modal form over a draft.
 *
 * `spec.tabs` is a list of `{ label, rows }`; a row is one of
 *   `{ kind:'int'|'float', path, label, unit, min, max, step, field }`
 *   `{ kind:'enum', path, label, options, field }`
 *   `{ kind:'bool', path, label, field }`
 *   `{ kind:'text', label, value }`      -- read only
 *   `{ kind:'note', tone, text }`         -- a paragraph, not a control
 *
 * `spec.check(draft)` may return `{ complaints, derived }`; it runs debounced on
 * every edit and once before 确定. `field` on a row is the id a complaint names.
 *
 * The draft is the only thing that changes while the dialog is open. 确定 is
 * what hands it back, so 取消 cannot leave a half-applied edit behind -- the
 * rule the egui dialogs were held to, restated here because a form is exactly
 * where it is easiest to break.
 */
function openFormDialog(spec) {
  const dlg = $('#dlg');
  dlg.replaceChildren();

  const head = el('header');
  head.appendChild(el('h3', null, esc(spec.title)));
  if (spec.subtitle) head.appendChild(el('p', null, esc(spec.subtitle)));
  // An explicit close in the header, not only 取消 in the footer. The parameter
  // dialog has five tabs and runs past the bottom of a small window; a footer
  // button that is off-screen is the same as no button, and a modal with no
  // visible way out is a trap.
  const closeX = el('button', 'x', '×');
  closeX.title = '关闭 (Esc)';
  closeX.onclick = () => closeDialog();
  head.appendChild(closeX);
  dlg.appendChild(head);

  let draft = JSON.parse(JSON.stringify(spec.value));
  let complaints = [];
  let dirty = 0;
  /** Set by a `bar` row; null until one is built. */
  let progress = null;
  /** While true, `recheck` must not re-enable 确定 behind the caller's back. */
  let busy = false;

  // The tab strip, only when there is more than one tab.
  let active = 0;
  const strip = el('div', 'tabs');
  const body = el('div', 'body');
  const panes = [];

  if (spec.tabs.length > 1) {
    spec.tabs.forEach((tab, i) => {
      const b = el('button', 'tab' + (i === 0 ? ' active' : ''), esc(tab.label));
      b.onclick = () => {
        active = i;
        $$('.tab', strip).forEach((t, j) => t.classList.toggle('active', j === i));
        panes.forEach((p, j) => { p.hidden = j !== i; });
      };
      strip.appendChild(b);
    });
    dlg.appendChild(strip);
  }

  const rowsByField = new Map();
  /** Every control, so 恢复默认 can redraw them from the draft. */
  const controls = [];

  spec.tabs.forEach((tab, i) => {
    const pane = el('div', 'tabpane');
    pane.hidden = i !== active;

    tab.rows.forEach((row) => {
      if (row.kind === 'note') {
        pane.appendChild(el('div', `note ${row.tone ?? 'i'}`, esc(row.text)));
        return;
      }
      if (row.kind === 'hint') {
        pane.appendChild(el('p', 'hint', esc(row.text)));
        return;
      }
      if (row.kind === 'bar') {
        // A progress bar as a row rather than as a footer element: it belongs
        // next to the frame range it is counting, not next to the buttons.
        const wrap = el('div', 'runbar');
        wrap.hidden = true;
        const fill = el('i');
        wrap.appendChild(fill);
        const label = el('div', 'runlabel');
        pane.appendChild(wrap);
        pane.appendChild(label);
        progress = { wrap, fill, label };
        return;
      }

      const line = el('div', 'f');
      // A row without a label is a full-width control (a lone checkbox, a
      // progress bar). Rendering `undefined` in the label column is what the
      // first version did, and it looked like a broken build.
      if (row.label != null) line.appendChild(el('label', null, esc(row.label)));
      const ctl = el('div', 'ctl');
      let node = null;

      if (row.kind === 'text') {
        node = el('span', 'ro', esc(row.value));
        ctl.appendChild(node);
      } else if (row.kind === 'bool') {
        node = el('input');
        node.type = 'checkbox';
        node.checked = Boolean(pathGet(draft, row.path));
        node.onchange = () => { pathSet(draft, row.path, node.checked); touch(); };
        const wrap = el('label', 'chk');
        wrap.appendChild(node);
        wrap.appendChild(document.createTextNode(row.text ?? ''));
        ctl.appendChild(wrap);
      } else if (row.kind === 'enum') {
        node = el('select');
        row.options.forEach((name) => {
          const option = el('option', null, esc(optionLabel(row.optionsKey, name)));
          option.value = name;
          node.appendChild(option);
        });
        node.value = pathGet(draft, row.path);
        node.onchange = () => { pathSet(draft, row.path, node.value); touch(); };
        ctl.appendChild(node);
      } else {
        node = el('input');
        node.type = 'number';
        node.value = pathGet(draft, row.path);
        if (row.min != null) node.min = row.min;
        if (row.max != null) node.max = row.max;
        node.step = row.kind === 'int' ? 1 : (row.step ?? 'any');
        node.oninput = () => {
          const raw = node.value.trim();
          // An empty box is "not filled in yet", not zero: writing 0 here would
          // make a half-typed number look like a deliberate one.
          if (raw === '') return;
          const n = Number(raw);
          if (!Number.isFinite(n)) return;
          pathSet(draft, row.path, row.kind === 'int' ? Math.round(n) : n);
          touch();
        };
        ctl.appendChild(node);
        if (row.unit) ctl.appendChild(el('span', 'unit', esc(row.unit)));
      }

      if (row.hint) ctl.appendChild(el('span', 'hint', esc(row.hint)));
      line.appendChild(ctl);

      if (row.field) {
        const message = el('span', 'hint bad');
        message.hidden = true;
        line.appendChild(message);
        rowsByField.set(row.field, { line, message });
      }
      if (node && row.path) controls.push({ row, node });
      pane.appendChild(line);
    });

    panes.push(pane);
    body.appendChild(pane);
  });
  dlg.appendChild(body);

  /** Write the draft back into every control. */
  function render() {
    controls.forEach(({ row, node }) => {
      const value = pathGet(draft, row.path);
      if (row.kind === 'bool') node.checked = Boolean(value);
      else node.value = value;
    });
  }

  /**
   * The handle a caller gets while the dialog is open.
   *
   * A form that only reports back through 确定 cannot drive a long job: the run
   * dialog has to start a batch, show its progress and turn 取消 into 停止计算
   * without closing. `onOk` returning `false` plus this object is the smallest
   * surface that makes that possible.
   */
  const api = {
    draft: () => draft,
    close: closeDialog,
    status: (text, bad) => {
      status.textContent = text;
      status.className = bad ? 'fstatus bad' : 'fstatus';
    },
    progress: (done, total, text) => {
      if (!progress) return;
      progress.wrap.hidden = false;
      const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
      progress.fill.style.width = `${pct}%`;
      progress.label.textContent = text ?? `${done}/${total} · ${pct}%`;
    },
    busy: (on) => {
      busy = on;
      ok.disabled = on || complaints.length > 0;
      cancel.textContent = on ? '停止计算' : '取消';
    },
    complaints: () => complaints,
  };

  const footer = el('footer');
  const status = el('span', 'fstatus');
  if (spec.onReset) {
    const reset = el('button', 'btn', '恢复默认');
    reset.onclick = async () => {
      // The draft only. `plan_defaults` installs nothing, so 取消 still undoes
      // this -- a reset that wrote the plan in force would not be undoable.
      //
      // Awaited, because the caller's `onReset` fetches from the backend: a
      // `JSON.stringify` of the pending Promise is `{}`, which would blank the
      // form and look like a crash.
      try {
        draft = JSON.parse(JSON.stringify(await spec.onReset()));
      } catch (e) {
        status.textContent = `读取默认值失败：${e}`;
        status.className = 'fstatus bad';
        return;
      }
      render();
      touch();
    };
    footer.appendChild(reset);
  }
  footer.appendChild(status);
  const cancel = el('button', 'btn', '取消');
  // `onCancel` returning true means "I handled it": the run dialog uses this to
  // turn 取消 into 停止计算 without closing the window on the first click.
  cancel.onclick = () => {
    if (spec.onCancel?.()) return;
    closeDialog();
  };
  footer.appendChild(cancel);
  const ok = el('button', 'btn primary', esc(spec.okLabel ?? '确定'));
  footer.appendChild(ok);
  dlg.appendChild(footer);

  $('#scrim').classList.add('on');
  // A dialog that opens with nothing focused makes the user click before they
  // can type, and on a form whose first field is the one that matters most that
  // is a click for nothing.
  const first = controls.find(({ row }) => row.kind !== 'text');
  if (first) setTimeout(() => first.node.focus(), 0);

  function touch() {
    dirty += 1;
    const mine = dirty;
    setTimeout(() => { if (mine === dirty) recheck(); }, 140);
  }

  async function recheck() {
    if (!spec.check) return;
    let verdict;
    try {
      verdict = await spec.check(draft);
    } catch (e) {
      status.textContent = `校验失败：${e}`;
      status.className = 'fstatus bad';
      ok.disabled = true;
      return;
    }
    complaints = verdict.complaints ?? [];

    rowsByField.forEach(({ line, message }) => {
      line.classList.remove('bad');
      message.hidden = true;
    });
    complaints.forEach((c) => {
      const slot = rowsByField.get(c.field);
      if (!slot) return;
      slot.line.classList.add('bad');
      slot.message.textContent = c.message;
      slot.message.hidden = false;
    });

    ok.disabled = busy || complaints.length > 0;
    if (complaints.length) {
      status.textContent = complaints[0].message;
      status.className = 'fstatus bad';
    } else {
      status.textContent = verdict.derived ?? '';
      status.className = 'fstatus';
    }
  }

  ok.onclick = async () => {
    ok.disabled = true;
    try {
      // `false` means "still working, keep me open". The run dialog returns it
      // while a batch is going, because closing would take the progress with
      // it.
      const keep = await spec.onOk(draft, api);
      if (keep !== false) closeDialog();
    } catch (e) {
      status.textContent = String(e);
      status.className = 'fstatus bad';
      ok.disabled = false;
    }
  };

  recheck();
  spec.onReady?.(api);
}

/** The label for an option name, from the table the dropdown belongs to. */
function optionLabel(table, name) {
  return (OPTION_LABELS[table] ?? {})[name] ?? name;
}

function showAbout() {
  const info = state.info ?? {};
  openDialog({
    title: '关于 hicorr',
    subtitle: '高性能 Rust 实现的 2D / 3D 立体 / 体积 DIC',
    rows: [
      ['版本', info.version ?? '—'],
      ['计算设备', info.gpu ? 'CPU + GPU' : 'CPU（本构建未启用 GPU）'],
      ['运行环境', TAURI ? 'Tauri + WebView2' : '浏览器（仅界面预览）'],
    ],
  });
}

/* ============================ tooltips ============================ */

/* The prototype positions `#tip` from script; the browser's own `title` is
 * slow and cannot be styled, and a DIC toolbar needs its shortcut visible
 * without a one-second hover. */
function wireTooltips() {
  const tip = $('#tip');
  let timer = 0;

  document.addEventListener('pointerover', (e) => {
    const target = e.target.closest('[data-tip]');
    if (!target) return;
    clearTimeout(timer);
    const text = target.getAttribute('data-tip');
    timer = setTimeout(() => {
      const rect = target.getBoundingClientRect();
      tip.textContent = text;
      tip.style.display = 'block';
      tip.style.left = `${Math.min(rect.left, window.innerWidth - 350)}px`;
      tip.style.top = `${rect.bottom + 6}px`;
    }, 420);
  });

  document.addEventListener('pointerout', () => {
    clearTimeout(timer);
    tip.style.display = 'none';
  });
}

/* ============================ keyboard ============================ */

function wireKeys() {
  document.addEventListener('keydown', (e) => {
    if (e.target.matches('input, textarea, select')) return;
    if (e.key === 'Escape') {
      // Escape means "leave the thing I am in", innermost first: a half-drawn
      // polygon, then the armed tool, then the dialog. A user who armed a tool
      // by mistake expects one Escape to give the view back to their pan, not
      // to close a window they may not even have open.
      if (state.left?.cancelDraft()) return;
      if (state.roiTool) { armRoi(null); return; }
      closeDialog();
      return;
    }
    if (e.key === 'Enter' && state.left?.draft?.kind === 'polygon') {
      e.preventDefault();
      state.left.closePolygon();
      return;
    }

    const mod = e.ctrlKey || e.metaKey;
    if (mod && e.key.toLowerCase() === 'o') { e.preventDefault(); runAction('project-open'); return; }
    if (mod && e.key.toLowerCase() === 'i') { e.preventDefault(); runAction('open-sequence'); return; }
    if (mod && e.key.toLowerCase() === 'e') { e.preventDefault(); DIALOGS['D-020'](); return; }
    if (e.key === 'Home') { e.preventDefault(); runAction('reset-view'); return; }
    // F9 and not Ctrl+P: the WebView's own accelerator table owns Ctrl+P and
    // opens its print preview before the page sees the key. `preventDefault`
    // does not stop it, and the print sheet covers the window it was pressed in.
    if (e.key === 'F9') { e.preventDefault(); runAction('run'); return; }
    if (!state.sequence) return;
    if (!mod) {
      // Every accelerator the 计算 menu advertises, and nothing else. `c` was
      // missing here for a whole round while the menu showed it: the shortcut
      // did nothing and 裁剪 looked broken.
      const tool = {
        r: 'roi-rect', e: 'roi-ellipse', p: 'roi-polygon', l: 'roi-lasso',
        c: 'roi-crop', i: 'roi-invert',
      }[e.key.toLowerCase()];
      if (tool) { e.preventDefault(); runAction(tool); return; }
    }

    if (e.key === 'ArrowRight' || e.key === 'PageDown') {
      e.preventDefault(); showFrame(Math.min(state.sequence.frames.length - 1, state.frame + 1));
    } else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {
      e.preventDefault(); showFrame(Math.max(0, state.frame - 1));
    }
  });
}

/* ============================ drag and drop ============================ */

/**
 * Dropping a folder on the window opens it.
 *
 * The paths come from Tauri's drag-drop event, not from the DOM's: a web view's
 * `dataTransfer.files` carries names but no paths, so the DOM event can only
 * ever say "something was dropped". Tauri hooks the platform's own drop target
 * and hands over real paths, which is what `open_sequence` needs.
 */
async function wireDrop() {
  const zone = $('#dropzone');

  // Still cancelled on the DOM side, or the web view navigates to the dropped
  // file and the application disappears.
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => e.preventDefault());

  if (!TAURI?.webview?.getCurrentWebview) return;
  const webview = TAURI.webview.getCurrentWebview();

  try {
    await webview.onDragDropEvent((event) => {
      const payload = event.payload;
      if (payload.type === 'over') {
        zone.classList.add('on');
        return;
      }
      zone.classList.remove('on');
      if (payload.type !== 'drop') return;

      const path = payload.paths?.[0];
      if (!path) return;
      // A dropped image means "the folder this came from", because a sequence
      // is a folder and picking one frame out of it is not a use case.
      const looksLikeImage = /\.(png|jpe?g|tiff?|bmp)$/i.test(path);
      const dir = looksLikeImage ? path.replace(/[\\/][^\\/]+$/, '') : path;
      loadSequence(dir);
    });
  } catch (e) {
    log('warn', 'studio::app', `拖放不可用：${e}`);
  }
}

/* ============================ boot ============================ */

async function boot() {
  // The prototype's `#hint` box is a prototype affordance; a real window has no
  // room for a permanent note about itself.
  const toastBox = el('div');
  toastBox.id = 'toast';
  document.body.appendChild(toastBox);
  const zone = el('div');
  zone.id = 'dropzone';
  zone.textContent = '把图像文件夹拖进来';
  document.body.appendChild(zone);

  buildMenus();
  buildToolbar();
  wireTabGroups();
  wireTooltips();
  wireKeys();
  wireBottomResize();
  wireSplitter();
  wireLayers();
  wireSpecklePanel();
  wireCloudOrbit();
  // The strip the window starts with: a 3D project is about speckle until a
  // calibration is loaded, so the cloud views are what it offers.
  setStage('speckle');
  renderSpecklePanel();
  renderSpeckleTree();
  wireDialogStubs();
  await wireDrop();

  // The prototype is drawn for a stereo project: two camera viewports side by
  // side, the result below. `applyMode` decides which of the two shells is up;
  // it is called once the mode is known, further down.
  $('#center').classList.add('two-d');

  state.left = new Viewport($('#cv-l'), $('#ov-l'), {
    // Chained, not a second `drawExtra` key: a duplicate key is silently
    // overwritten (the last one wins) and the calib overlay never drew on the
    // left viewport at all. The parameter list is the callback's own --
    // `draw()` calls `drawExtra(ctx, this)` -- and an arrow written as `(vp)`
    // would take the *context* as the viewport: every left-hand draw threw on
    // `vp.extent`, which `showFrame` caught and reported as a decode failure.
    drawExtra: (ctx, vp) => { drawCameraLayer(ctx, vp); drawCalibOverlay(ctx, vp); },
    label: '未加载序列',
    // The ROI is drawn on the frame it applies to, by the same drag that pans
    // the view. One gesture, one place, no second window.
    onRoi: commitRoi,
    // Clicking the frame selects the POI under it, and that selection is what
    // the map rings, the table highlights and the inspector describes. Without
    // this the two viewports showed the same field and could not be matched up
    // point by point.
    onClick: (point) => {
      // The calibration views are charts and pictures, not POI fields: a click
      // in the bar chart picks a pose, and a click in a map picks a point.
      if (state.resultView === 'rcalib') {
        pickPoseFromChart(point);
        return;
      }
      const index = poiAt(point);
      if (index >= 0) selectPoi(index);
    },
  });
  // No right-camera viewport at all in 2D. Constructing one over a `display:none`
  // parent would leave it with a 0x0 backing store and a ResizeObserver that
  // never fires.
  state.right = null;
  // The result view shares the camera viewports' pan and zoom; it just has a
  // map drawn into it instead of an image.
  state.resultVp = new Viewport($('#cv-result'), $('#ov-result'), {
    label: '尚无计算结果',
    drawExtra: drawResultLayer,
    onRoi: commitProfile,
    onClick: (point) => {
      // The calibration views are charts and pictures, not POI fields: a click
      // in the bar chart picks a pose, and a click in a map picks a point.
      if (state.resultView === 'rcalib') {
        pickPoseFromChart(point);
        return;
      }
      if (state.kind === 'stereo') {
        // The 3D cloud: same gesture, millimetre space, lattice-index identity.
        const pos = cloudAt(point);
        if (pos >= 0) selectPoi3d(pos);
        return;
      }
      const index = poiAt(point);
      if (index >= 0) selectPoi(index);
    },
  });
  state.viewports = [state.left];
  refreshToolbar();

  log('info', 'studio::app', 'hicorr 前端已启动');

  if (!TAURI) {
    log('warn', 'studio::app', '未在 Tauri 中运行：只能查看界面，不能读取文件。');
    setStatusState('idle', '仅界面预览');
    renderTree();
    renderSpeckleTree();
    renderTimeline();
    updateResultOverlay();
    return;
  }

  try {
    state.info = await invoke('app_info');
    log('info', 'studio::app', `hicorr ${state.info.version} · ${state.info.gpu ? 'GPU 可用' : 'CPU 构建'}`);
  } catch (e) {
    log('error', 'studio::app', `读取应用信息失败：${e}`);
  }

  // Asked rather than assumed: the backend owns whether a project is open, and
  // a page that starts by assuming "none" would disagree with it the moment the
  // backend learns to reopen the last one.
  state.project = await invoke('project_current').catch(() => null);
  // Same for the mode. A project carries its kind, so opening one overrides
  // whatever the startup dialog said.
  const mode = await invoke('app_mode').catch(() => 'dic2d');
  applyMode(state.project?.kind ?? mode);
  await syncPlanState();
  // A calibration saved with the project comes back as a tree node -- the same
  // registerCalib a fresh solve uses, so reopen and re-solve look identical.
  const solved = await invoke('stereo_status').catch(() => null);
  if (solved) {
    registerCalib({ id: solved.rig, summary: solved.summary });
    state.stereo = solved.summary;
    state.activeCalib = solved.rig;
  }
  renderTree();
  renderSpeckleTree();
  renderTimeline();
  renderProgressPane();
  updateResultOverlay();

  // A directory named on the command line was opened before the window existed;
  // adopting it here is what makes `hicorr-app <folder>` work.
  try {
    const existing = await invoke('current_sequence');
    if (existing) {
      await adoptSequence(existing);
    } else {
      log('info', 'studio::project', '用「文件 → 导入图像序列…」打开一个图像文件夹开始。');
    }
  } catch (e) {
    log('error', 'studio::project', `读取当前序列失败：${e}`);
  }

  setStatusState('ok', '就绪');
  updateStatus();

  // The startup question, asked only when there is nothing to be in the middle
  // of: a folder on the command line or an open project already answers it.
  if (!state.sequence && !state.project) showModePicker();
}

window.addEventListener('DOMContentLoaded', boot);

/* ======================= the pair-list dialog ======================= */

/**
 * Pick one or more image files, and say which folder they came from.
 *
 * A *file* picker, not a folder picker, and that is the whole point: Windows'
 * folder picker hides files, so a folder holding ninety-four TIFFs and nothing
 * else shows an empty list and the user has no way to tell "wrong folder" from
 * "the picker is broken". Picking a file also answers "which images" -- a
 * folder with three good poses among fifty is a normal thing to have.
 */
async function pickImages(title, start) {
  if (!TAURI) return null;
  let picked;
  try {
    picked = await pickDirectory({
      directory: false,
      multiple: true,
      title,
      defaultPath: start,
      filters: [
        { name: '图像', extensions: ['tif', 'tiff', 'png', 'bmp', 'jpg', 'jpeg'] },
      ],
    });
  } catch (e) {
    log('error', 'studio::import', `文件选择器失败：${e}`);
    toast(String(e), 'err');
    return null;
  }
  if (!picked) return null;
  const files = (Array.isArray(picked) ? picked : [picked])
    .map((p) => (typeof p === 'string' ? p : p.path ?? p))
    .filter(Boolean);
  if (!files.length) return null;
  const dir = files[0].replace(/[/\\][^/\\]+$/, '');
  return { dir, files };
}

/**
 * The dialog that both imports use: a list of image pairs, one row each.
 *
 * `mode` decides what the two columns are. A calibration folder holds both
 * cameras as `_0` / `_1` of one stem, so one picker fills both columns and the
 * second column is a *check* on the pairing rather than an input. A speckle
 * sequence is two folders of plain frames, so each column is picked on its own.
 *
 * The table is the point: a folder whose pairing is wrong has to look wrong
 * before anything is solved, because a calibration from mismatched poses
 * produces numbers, not an error.
 */
function pairDialog({ title, intro, mode, name, okLabel = '确定', onOk }) {
  const box = el('div');
  box.className = 'pairdlg';
  const flags = {};
  const state = {
    cameras: 2,
    // Calibration folders usually ship both cameras in one folder; speckle
    // sequences are usually two. The switch exists because "usually" is not
    // "always", and guessing wrong produces a pairing nobody asked for.
    layout: mode === 'calib' ? 'paired' : 'split',
    name: name ?? (mode === 'calib' ? 'Calibration0' : 'Speckle0'),
    first: null,
    second: null,
    rows: [],
    chosen: new Set(),
  };

  box.innerHTML = `
    <div class="pairbox">
      <header>
        <span class="grip">▦</span>
        <h2>${esc(title)}</h2>
        <button class="x" data-act="cancel" title="关闭">✕</button>
      </header>
      <p class="intro">${esc(intro)}</p>
      <div class="fields">
        <label>相机数 <select data-f="cameras"><option value="2">2</option><option value="1">1</option></select></label>
        <label>目录布局
          <select data-f="layout">
            <option value="paired">一个文件夹（_0 / _1 成对）</option>
            <option value="split">两个文件夹（左右分开）</option>
          </select>
        </label>
        <label class="wide">名称 <input data-f="name" value="${esc(state.name)}" spellcheck="false"></label>
      </div>
      ${mode === 'calib' ? `<div class="flagrow">${CALIB_FLAGS.map(
        ([key, label, hint]) =>
          `<label title="${esc(hint)}"><input type="checkbox" data-flag="${key}"> ${esc(label)}</label>`,
      ).join('')}</div>` : ''}
      <div class="tablewrap">
        <table class="pairs">
          <thead>
            <tr>
              <th class="idx">#</th>
              <th class="st">状态</th>
              <th class="cam" data-cam="0">相机 1<span>点击选择文件夹</span></th>
              <th class="cam" data-cam="1">相机 2<span>点击选择文件夹</span></th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
        <div class="emptypair">还没有选择文件夹</div>
      </div>
      <footer>
        <span class="fstat"></span>
        <button class="btn" data-act="all">全选</button>
        <button class="btn" data-act="none">全不选</button>
        <button class="btn primary" data-act="ok" disabled>${esc(okLabel)}</button>
        <button class="btn" data-act="cancel">取消</button>
      </footer>
    </div>`;
  document.body.appendChild(box);

  const $ = (sel) => box.querySelector(sel);
  const tbody = $('tbody');

  const render = () => {
    const count = state.rows.length;
    tbody.innerHTML = state.rows
      .map((row, i) => {
        const on = state.chosen.has(i);
        return `<tr data-i="${i}" class="${on ? '' : 'off'}">
          <td class="idx">${i + 1}</td>
          <td class="st"><input type="checkbox" data-i="${i}" ${on ? 'checked' : ''}></td>
          <td class="cam">${esc(row.first ?? '—')}</td>
          <td class="cam">${esc(row.second ?? '—')}</td>
        </tr>`;
      })
      .join('');
    $('.emptypair').hidden = count > 0;
    const chosen = state.chosen.size;
    $('.fstat').textContent = count ? `${chosen} / ${count} 对选中` : '';
    $('[data-act="ok"]').disabled = chosen === 0;
    // The header says what the column holds once it holds something.
    for (const cam of [0, 1]) {
      const th = $(`th[data-cam="${cam}"]`);
      const dir = cam === 0 ? state.first : state.second;
      th.querySelector('span').textContent = dir ? dir : '点击选择文件夹';
      th.classList.toggle('filled', !!dir);
      th.classList.toggle('muted', cam === 1 && mode === 'calib');
    }
    $('[data-f="cameras"]').value = String(state.cameras);
    $('[data-f="layout"]').value = state.layout;
    // In the paired layout the second column is filled from the first folder,
    // so it is a check on the pairing rather than an input.
    $(`th[data-cam="1"]`).classList.toggle('muted', state.layout === 'paired');
  };

  const pickColumn = async (cam) => {
    if (cam === 1 && state.layout === 'paired') {
      toast('当前是一个文件夹的布局：两个相机都在里面，以 _0 / _1 结尾成对', 'info');
      return;
    }
    const picked = await pickImages(
      cam === 0 ? '选相机 1 的图像（可多选）' : '选相机 2 的图像（可多选）',
      state.first ?? state.second ?? state.sequence?.dir,
    );
    if (!picked) return;
    if (cam === 0) state.first = picked.dir;
    else state.second = picked.dir;

    if (state.layout === 'paired') {
      // One folder, `_0` / `_1` pairs: the backend reads the pairing so the
      // dialog and the solver cannot disagree about which two files are a pose.
      // The *folder* is the unit -- `open_stereo` and `stereo_calibrate` both
      // re-read all of it -- so listing only the stems the picker happened to
      // return would show three rows for a fifty-four-pose folder and promise a
      // selection nothing downstream honours.
      try {
        const rows = await invoke('list_pairs', { folder: picked.dir });
        state.rows = rows.map((r) => ({ first: r.first, second: r.second, stem: r.stem }));
      } catch (e) {
        log('error', 'hicorr_stereo', `读不到成对图像：${e}`);
        toast(String(e), 'err');
        state.rows = [];
      }
      state.chosen = new Set(state.rows.map((_, i) => i));
    } else {
      // Two folders: the rows are frame indices, and the pairing is "the same
      // index in both", which is what `open_stereo` requires anyway. The frame
      // list comes from the backend, which is the only place that knows what
      // decodes -- a folder of TIFFs and one of PNGs look the same to a glob.
      try {
        const rows = await invoke('list_frames', {
          first: state.first,
          second: state.second,
        });
        // A speckle sequence is used whole: the pairing is by index, so
        // dropping some rows would break the correspondence rather than trim
        // it. The picked files decide the *folder*; every frame in it counts.
        state.rows = rows;
      } catch (e) {
        state.rows = [];
        if (state.first && state.second) {
          log('warn', 'hicorr_io', `读不到帧列表：${e}`);
          toast(String(e), 'err');
        }
      }
      state.chosen = new Set(state.rows.map((_, i) => i));
    }
    render();
  };

  box.addEventListener('click', async (event) => {
    const th = event.target.closest('th[data-cam]');
    if (th) {
      await pickColumn(Number(th.dataset.cam));
      return;
    }
    const act = event.target.closest('[data-act]')?.dataset.act;
    if (!act) return;
    if (act === 'cancel') {
      box.remove();
      return;
    }
    if (act === 'all') {
      state.chosen = new Set(state.rows.map((_, i) => i));
      render();
      return;
    }
    if (act === 'none') {
      state.chosen = new Set();
      render();
      return;
    }
    if (act === 'ok') {
      const picked = [...state.chosen].sort((a, b) => a - b).map((i) => state.rows[i]);
      box.remove();
      onOk({
        name: state.name,
        layout: state.layout,
        first: state.first,
        second: state.second,
        rows: picked,
        flags,
      });
    }
  });

  box.addEventListener('change', (event) => {
    const box2 = event.target;
    if (box2.dataset.flag) {
      flags[box2.dataset.flag] = box2.checked;
      return;
    }
    if (box2.dataset.i != null) {
      const i = Number(box2.dataset.i);
      if (box2.checked) state.chosen.add(i);
      else state.chosen.delete(i);
      render();
      return;
    }
    if (box2.dataset.f === 'cameras') {
      state.cameras = Number(box2.value);
      if (state.cameras === 1) state.second = null;
      render();
      return;
    }
    if (box2.dataset.f === 'layout') {
      // Changing the layout invalidates both columns: a folder picked as
      // "camera 1" in one layout means something else in the other.
      state.layout = box2.value;
      state.first = null;
      state.second = null;
      state.rows = [];
      state.chosen = new Set();
      render();
      return;
    }
    if (box2.dataset.f === 'name') state.name = box2.value;
  });

  render();
  return box;
}

/* ===================== the calibration result views ===================== */

/**
 * Fetch what the last calibration found, pose by pose.
 *
 * Kept in `state.calib` because both views read it: the bar chart of errors and
 * the detection overlay are the same measurement seen two ways, and a second
 * fetch would be a second chance for them to disagree.
 */
async function refreshCalibReport(rig = state.activeCalib) {
  if (!TAURI) return;
  try {
    state.calib = await invoke('calib_report', { rig: rig ?? null });
  } catch (e) {
    state.calib = null;
    log('warn', 'hicorr_stereo', `读取标定报告失败：${e}`);
  }
  // The tree's 内参/外参/RMS branches read the node's own copy; the report
  // behind the result views and the one behind the tree are the same fetch.
  const c = state.calibs.find((x) => x.id === rig);
  if (c) c.detail = state.calib;
  state.resultVp?.draw();
  updateResultOverlay();
}

/**
 * Turn a click in the error chart into "show that pose in the viewports".
 *
 * The detection is not a separate picture any more: the camera viewports draw
 * it at full resolution over the frame itself, which is the only place a dot's
 * position can be judged. A click here is a jump, not a second view.
 */
function pickPoseFromChart(point) {
  const report = state.calib;
  if (!report?.poses.length) return;
  const vp = state.resultVp;
  if (!vp) return;
  const pad = 26;
  const lines = reportLines(report);
  const top = pad + 22 + lines * 17 + 18;
  const chart = { x: pad, y: top, w: vp.width - 2 * pad, h: vp.height - top - pad };
  if (point.y < chart.y || point.y > chart.y + chart.h) return;
  const step = chart.w / report.poses.length;
  const index = Math.floor((point.x - chart.x) / step);
  if (index < 0 || index >= report.poses.length) return;
  const frame = poseIndex(report.poses[index].stem);
  if (frame >= 0) showFrame(frame);
}

/**
 * The 标定结果 panel's text, one entry per line.
 *
 * Shared with the chart's click handler: the bars begin below the text, and a
 * hard-coded line count in two places is how a click ends up selecting the pose
 * three rows above the one under the cursor.
 */
function reportLines(report) {
  const s = report.summary;
  const b = report.board;
  return [
    `方向点 ${b.marks.length} 个：${b.marks.map((m) => `(${m[0]},${m[1]})`).join(' ')}`,
    `位姿 ${s.used} 用 / ${s.failed} 剔除 · 视图 ${b.views_placed} 拼上 / ${b.views_rejected} 未拼`,
    `rms ${fmtNum(s.rms, 3)} px · 极线最差 ${fmtNum(s.worst_epipolar, 3)} px`,
    // The single-camera answer, which is the one that says whether a lens or a
    // set of frames is the problem: the pair's rms above is what the two cameras
    // achieve *together*, and it can be small while one side is carrying the
    // error.
    report.mono
      ? `单目 rms · 相机 1 ${fmtNum(report.mono[0].rms, 3)} · 相机 2 ${fmtNum(report.mono[1].rms, 3)} px`
      : '单目 rms · 从文件读入的标定没有记录',
    // Which frame the extrinsics came from, and the bar it had to clear: with
    // this estimator the answer is one frame, and naming it is the difference
    // between a number and a number that can be checked.
    report.chosen_stem
      ? `阈值 ${fmtNum(report.threshold, 3)} px · 外参取自 ${report.chosen_stem}`
      : '外参取自 · 从文件读入的标定没有记录',
    `fx ${fmtNum(s.fx, 1)}  fy ${fmtNum(s.fy, 1)}  cx ${fmtNum(s.cx, 1)}  cy ${fmtNum(s.cy, 1)}`,
    `基线 ${fmtNum(s.baseline, 2)} mm · 工作距离 ${s.distance ? fmtNum(s.distance, 1) + ' mm' : '未记录'}`,
  ];
}

/**
 * The 标定结果 view: the numbers, and one bar per pose.
 *
 * The bars are the point. A single RMS says how good the solve is on average; the
 * distribution says whether it is uniformly mediocre or three poses dragging it
 * down, and those are different problems with different answers. Bars for the
 * rejected poses are drawn hollow, so "dropped" is visible rather than inferred
 * from a gap.
 */
function drawCalibLayer(ctx, vp) {
  const report = state.calib;
  const w = vp.width;
  const h = vp.height;
  const pad = 26;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';

  if (!report) {
    ctx.font = '12px system-ui, sans-serif';
    ctx.fillStyle = cssVar('--muted');
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('尚无标定结果', w / 2, h / 2);
    return;
  }

  const s = report.summary;
  const b = report.board;
  ctx.fillStyle = cssVar('--fg');
  ctx.font = '600 13px system-ui, sans-serif';
  ctx.fillText(`板面 ${b.rows} 行 × ${b.cols} 列`, pad, pad);
  ctx.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillStyle = cssVar('--muted');
  const lines = reportLines(report);
  lines.forEach((line, i) => ctx.fillText(line, pad, pad + 22 + i * 17));

  // One bar per pose, scaled to the worst.
  const top = pad + 22 + lines.length * 17 + 18;
  const chart = { x: pad, y: top, w: w - 2 * pad, h: h - top - pad };
  if (chart.h < 40) return;
  const values = report.poses.map((p) => p.rms ?? 0);
  const worst = Math.max(...values, s.rms, 1e-3);
  const step = chart.w / Math.max(values.length, 1);
  ctx.strokeStyle = cssVar('--border');
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(chart.x, chart.y + chart.h + 0.5);
  ctx.lineTo(chart.x + chart.w, chart.y + chart.h + 0.5);
  ctx.stroke();

  values.forEach((value, i) => {
    const pose = report.poses[i];
    const bar = (value / worst) * chart.h;
    const x = chart.x + i * step;
    const selected = i === state.pose;
    if (pose.used) {
      ctx.fillStyle = selected ? cssVar('--accent') : 'rgba(90, 140, 200, 0.75)';
      ctx.fillRect(x + 1, chart.y + chart.h - bar, Math.max(step - 2, 1), bar);
    } else {
      ctx.strokeStyle = 'rgba(200, 90, 90, 0.8)';
      ctx.strokeRect(x + 1.5, chart.y + chart.h - Math.max(bar, 2) + 0.5, Math.max(step - 3, 1), Math.max(bar, 2) - 1);
    }
  });
  ctx.fillStyle = cssVar('--muted');
  ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText(`每个位姿的重投影误差（最高 ${fmtNum(worst, 3)} px）· 空心 = 被剔除 · 点击选一列看检测图`,
    chart.x, chart.y + chart.h + 6);
}

/* ======================= the calibration target ======================= */

/**
 * What the target is: type, size, pitch -- or "measure it".
 *
 * The auto path exists because one board in the wild cannot be described: the
 * DIC Challenge target runs off the frame in every pose, and its label counts
 * *spacings* rather than dots, so neither an eyeball nor the printed number
 * gives the right row count. For every other board the numbers are better --
 * exact, cheap to check, and wrong in a way that says so.
 */
function boardDialog() {
  if (!TAURI) { notWired('标定板'); return; }
  const board = state.board;
  const box = el('div');
  box.id = 'boarddlg';
  box.innerHTML = `
    <div class="modebox">
      <h2>标定板</h2>
      <p>靶面形状与尺寸。间距是唯一必须知道的物理量——图像无法告诉你一毫米有多长。</p>
      <label class="check"><input type="checkbox" data-f="auto" ${board.auto ? 'checked' : ''}>
        自动检测板面<span>行列数与方向点位置从图像本身量出来（用于出框的靶面）</span></label>
      <div class="grid">
        <label>类型
          <select data-f="kind" ${board.auto ? 'disabled' : ''}>
            <option value="dots"${board.kind === 'dots' ? ' selected' : ''}>圆点阵</option>
            <option value="coded"${board.kind === 'coded' ? ' selected' : ''}>编码圆点阵</option>
            <option value="chess"${board.kind === 'chess' ? ' selected' : ''}>棋盘格</option>
          </select>
        </label>
        <label>行 <input type="number" min="2" max="60" data-f="rows" value="${board.rows}" ${board.auto ? 'disabled' : ''}></label>
        <label>列 <input type="number" min="2" max="60" data-f="cols" value="${board.cols}" ${board.auto ? 'disabled' : ''}></label>
        <label>间距 (mm) <input type="number" min="0.1" step="0.1" data-f="spacing" value="${board.spacing}"></label>
      </div>
      <p class="hint">棋盘格填的是<b>内角点</b>行列数；圆点阵填的是圆点行列数。</p>
      <footer>
        <button class="btn" data-act="cancel">取消</button>
        <button class="btn primary" data-act="ok">确定</button>
      </footer>
    </div>`;
  document.body.appendChild(box);

  const read = () => ({
    auto: box.querySelector('[data-f="auto"]').checked,
    kind: box.querySelector('[data-f="kind"]').value,
    rows: Math.max(2, Number(box.querySelector('[data-f="rows"]').value) || 8),
    cols: Math.max(2, Number(box.querySelector('[data-f="cols"]').value) || 9),
    spacing: Math.max(0.1, Number(box.querySelector('[data-f="spacing"]').value) || 3.5),
  });

  const sync = () => {
    const auto = box.querySelector('[data-f="auto"]').checked;
    for (const f of ['kind', 'rows', 'cols']) {
      box.querySelector(`[data-f="${f}"]`).disabled = auto;
    }
    box.querySelector('.grid').classList.toggle('off', auto);
  };
  box.addEventListener('change', (event) => {
    if (event.target.dataset.f === 'auto') sync();
  });
  box.addEventListener('click', (event) => {
    const act = event.target.closest('[data-act]')?.dataset.act;
    if (!act) return;
    if (act === 'ok') {
      state.board = read();
      log('info', 'hicorr_stereo', `标定板：${describeBoard(state.board)}`);
      renderSpecklePanel();
    }
    box.remove();
  });
  sync();
}

/**
 * The target, in words, for a log line or a panel row.
 *
 * Compact on purpose: the panel's value column is about fifteen CJK characters
 * wide, and a longer string is ellipsised -- "自动检测板面 · 间距 3.5 mm" was
 * clipped exactly where the number is.
 */
function describeBoard(board) {
  if (board.auto) return `自动检测 · ${board.spacing} mm`;
  const what = { dots: '圆点阵', coded: '编码圆点阵', chess: '棋盘格' }[board.kind] ?? board.kind;
  return `${what} ${board.rows}×${board.cols} · ${board.spacing} mm`;
}

/** Show the last calibration's results, fetching them if needed. */
async function showCalibResult() {
  if (!TAURI) { notWired('标定结果'); return; }
  if (!state.calib) await refreshCalibReport();
  if (!state.calib) {
    toast('还没有标定结果', 'err');
    return;
  }
  setStage('calib');
  selectResultTab('rcalib');
}

/* ==================== the detections over the frames ==================== */

/**
 * Bumped per overlay request.
 *
 * Two frame steps in quick succession issue two fetches, and the earlier one
 * can land second. Without this token the dots of pose 3 get drawn over the
 * image of pose 4 -- a whole-board shift that looks exactly like a detector
 * that is a few millimetres off, and is the one thing this payload must never
 * do: it is what the user checks the numbers against.
 */
let overlayToken = 0;

/**
 * Fetch the detections for one pose, for both cameras.
 *
 * The window draws them over the frames it is already showing, which is the only
 * way to answer "did it find the board": a count says how many, and a dot in the
 * wrong place is a picture.
 */
async function loadOverlay(pose) {
  if (!TAURI || !state.calib) return;
  const count = state.calib.poses.length;
  if (!count) return;
  const index = Math.max(0, Math.min(count - 1, pose));
  const token = ++overlayToken;
  const [left, right] = await Promise.all([
    invoke('calib_overlay', { pose: index, camera: 0 }).catch(() => null),
    invoke('calib_overlay', { pose: index, camera: 1 }).catch(() => null),
  ]);
  // A newer request is in flight: its answer is the one that belongs on screen.
  if (token !== overlayToken) return;
  // `pose` rides along so the draw can refuse an overlay that no longer belongs
  // to the frame in the viewports -- the image and the dots are one picture and
  // must come from the same pose.
  state.overlay = { pose: index, left, right };
  // What each camera found, in that viewport's own readout. The dots are drawn
  // there, so the count and the residual belong there too -- a second window
  // that shows the same picture at a different scale is a second thing to
  // reconcile.
  const found = state.calib.poses[index];
  const mono = monoForPose(state.calib, index);
  const label = (dots, err) =>
    `检测 ${dots ?? '—'} 点${err != null ? ` · 单目 ${fmtNum(err, 3)} px` : ''}`;
  if (state.left) state.left.info = found ? label(found.left_dots, mono?.[0]) : '';
  if (state.right) state.right.info = found ? label(found.right_dots, mono?.[1]) : '';
  state.left?.draw();
  state.right?.draw();
  state.left?.readout(null);
  state.right?.readout(null);
}

/**
 * Dots, marks and the board's own axes, drawn over a camera viewport.
 *
 * Each dot shows what was actually measured: the fitted outline as an ellipse
 * (`a`, `b`, `angle` ride along in the payload; zeros mean the edge fit failed
 * and the dot falls back to a cross), the centre as a small cross. Green is an
 * ordinary dot, red a marked one -- the marks are the datum the whole board is
 * stitched to, so they are worth seeing; a mark's bright core is outlined as a
 * second, inner ellipse. The axes are one cell long each, drawn from the first
 * dot that has a neighbour both ways: a lattice whose rows run bottom-up looks
 * perfectly regular until you see which way its X points, and then the pose
 * that was solved with the wrong handedness is obvious.
 */
function drawCalibOverlay(ctx, vp) {
  const overlay = state.overlay;
  // Dots belong to the frame they were measured on. A fetch that outlived a
  // frame step is dropped here rather than drawn a whole board off.
  if (!overlay || overlay.pose !== state.frame) return;
  const which = vp === state.right ? 'right' : 'left';
  const marks = overlay[which];
  if (!marks) return;

  const at = (x, y) => [vp.ox + x * vp.scale, vp.oy + y * vp.scale];
  const r = Math.max(2.5, Math.min(6, 4 * vp.scale));

  for (const [x, y, marked, a, b, angle, ia, ib] of marks.dots) {
    const [sx, sy] = at(x, y);
    ctx.strokeStyle = marked ? '#e04040' : 'rgba(47, 181, 106, 0.9)';
    ctx.lineWidth = marked ? 1.8 : 1.2;
    // The measured outline, in image pixels scaled to the view. An ellipse
    // that would be smaller than the cross it backs up is drawn anyway --
    // the cross is the centre, the outline is the size.
    if (a > 0 && b > 0) {
      ctx.beginPath();
      ctx.ellipse(sx, sy, a * vp.scale, b * vp.scale, angle, 0, Math.PI * 2);
      ctx.stroke();
      if (marked && ia > 0 && ib > 0) {
        ctx.beginPath();
        ctx.ellipse(sx, sy, ia * vp.scale, ib * vp.scale, angle, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    ctx.beginPath();
    ctx.moveTo(sx - r, sy);
    ctx.lineTo(sx + r, sy);
    ctx.moveTo(sx, sy - r);
    ctx.lineTo(sx, sy + r);
    ctx.stroke();
    if (marked && !(a > 0 && b > 0)) {
      // No fit to show: keep the old ring so a mark is still findable.
      ctx.beginPath();
      ctx.arc(sx, sy, r * 1.7, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  if (!marks.axes) return;
  const { origin, x, y } = marks.axes;
  const [ox, oy] = at(origin[0], origin[1]);
  // One cell, not three: the axes say which way the board's own rows and
  // columns run, and a three-cell arrow at a corner leaves the frame.
  const arrow = (dx, dy, colour, label) => {
    const [tx, ty] = at(origin[0] + dx, origin[1] + dy);
    ctx.strokeStyle = colour;
    ctx.fillStyle = colour;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(ox, oy);
    ctx.lineTo(tx, ty);
    ctx.stroke();
    const angle = Math.atan2(ty - oy, tx - ox);
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(tx - 9 * Math.cos(angle - 0.4), ty - 9 * Math.sin(angle - 0.4));
    ctx.lineTo(tx - 9 * Math.cos(angle + 0.4), ty - 9 * Math.sin(angle + 0.4));
    ctx.closePath();
    ctx.fill();
    ctx.font = '600 13px system-ui, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, tx + 6, ty);
  };
  arrow(x[0], x[1], '#3b82f6', 'X');
  arrow(y[0], y[1], '#f59e0b', 'Y');
}

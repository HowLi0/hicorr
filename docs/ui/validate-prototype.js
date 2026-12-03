#!/usr/bin/env node
// Structural validator for prototype.html.
//
//   node validate-prototype.js            # check only
//   node validate-prototype.js --dump     # also write the extracted script to _extracted.js
//
// It loads the prototype's <script> in an isolated vm context with a DOM stub,
// then asserts that every dialog in the `D` table is well formed and that every
// menu / toolbar entry points at a dialog that actually exists.
//
// Exit code 0 = all good, 1 = problems found (details on stdout).

const fs = require('fs');
const vm = require('vm');
const path = require('path');

const HTML = path.join(__dirname, 'prototype.html');
const html = fs.readFileSync(HTML, 'utf8');

const m = html.match(/<script>([\s\S]*)<\/script>/);
if (!m) {
  console.log('FATAL: no <script> block found in prototype.html');
  process.exit(1);
}
const src = m[1];
if (process.argv.includes('--dump')) {
  fs.writeFileSync(path.join(__dirname, '_extracted.js'), src);
}

// --- minimal DOM stub -------------------------------------------------------
const stub = () => ({
  className: '', innerHTML: '', textContent: '', value: '', hidden: false, rows: 0,
  style: new Proxy({}, { get: () => '', set: () => true }),
  dataset: {},
  appendChild() {}, querySelector: () => stub(), querySelectorAll: () => [],
  addEventListener() {}, classList: { add() {}, remove() {}, contains: () => false },
  setAttribute() {}, getBoundingClientRect: () => ({ left: 0, bottom: 0 }), focus() {},
});
const ctx = {
  console, Math, JSON, Date, String, Number, Array, Object, Boolean, RegExp, Error,
  document: {
    querySelector: () => stub(), querySelectorAll: () => [], createElement: () => stub(),
    createTextNode: () => stub(), createDocumentFragment: () => stub(),
    addEventListener() {}, body: stub(),
  },
  innerWidth: 1400, innerHeight: 900, setTimeout, clearTimeout,
};
ctx.window = ctx;
vm.createContext(ctx);

// Top-level `const` does not attach to the context, so wrap in an IIFE and
// publish the tables we need explicitly. `__renderAll` re-runs the real
// renderer over every dialog, so a crash in `renderDialog` (which the load-time
// calls never touch) still shows up as a failure.
const wrapped = '(function(){' + src + `
;globalThis.__D = D; globalThis.__MENUS = MENUS; globalThis.__TOOLS = TOOLS;
globalThis.__renderAll = function () {
  var bad = [];
  Object.keys(D).forEach(function (id) {
    try { renderDialog(id); } catch (e) { bad.push(id + ': ' + e.message); }
  });
  try { openConfirm('删除项目'); } catch (e) { bad.push('CONFIRM: ' + e.message); }
  return bad;
};
})()`;
try {
  vm.runInContext(wrapped, ctx, { filename: 'prototype.js' });
} catch (e) {
  console.log('RUNTIME ERROR: ' + e.message);
  process.exit(1);
}

const D = ctx.__D, MENUS = ctx.__MENUS, TOOLS = ctx.__TOOLS;
if (!D || !MENUS || !TOOLS) {
  console.log('FATAL: D / MENUS / TOOLS not found in script scope');
  process.exit(1);
}

// --- assertions -------------------------------------------------------------
let errs = 0, fields = 0, tabs = 0, tables = 0;
const bad = (id, msg) => { console.log('  ' + id + ': ' + msg); errs++; };

Object.entries(D).forEach(([id, d]) => {
  if (typeof d.t !== 'string') bad(id, 'missing title');
  if (typeof d.s !== 'string') bad(id, 'missing subtitle');
  if (!Array.isArray(d.b) || !d.b.length) bad(id, 'missing buttons');
  if (!Array.isArray(d.tabs) || !d.tabs.length) { bad(id, 'missing tabs'); return; }
  d.tabs.forEach(tb => {
    tabs++;
    if (typeof tb.n !== 'string') bad(id, 'tab missing name');
    if (!Array.isArray(tb.g) || !tb.g.length) { bad(id, 'tab "' + tb.n + '" has no groups'); return; }
    tb.g.forEach((g, gi) => {
      const where = 'tab "' + tb.n + '" g' + gi;
      if (g.tbl) {
        tables++;
        if (!Array.isArray(g.tbl.h) || !Array.isArray(g.tbl.r)) bad(id, where + ' bad table');
        else if (g.tbl.r.some(r => r.length !== g.tbl.h.length)) bad(id, where + ' row/col mismatch');
      } else if (g.ta != null) {
        if (typeof g.ta !== 'string') bad(id, where + ' ta not a string');
      } else if (g.wiz) {
        if (!Array.isArray(g.wiz)) bad(id, where + ' bad wiz');
      } else if (g.f) {
        g.f.forEach((f, fi) => {
          fields++;
          if (!Array.isArray(f) || f.length < 3 || f.length > 5) bad(id, where + ' field ' + fi + ' bad arity');
          else if (typeof f[0] !== 'string' || typeof f[1] !== 'string') bad(id, where + ' field ' + fi + ' bad label/type');
        });
      } else {
        bad(id, where + ' empty');
      }
    });
  });
});

// every menu / toolbar dialog reference must resolve
const ids = new Set(Object.keys(D));
const refs = new Set();
MENUS.forEach(mm => (mm.i || []).forEach(it => { if (it.d && it.d !== 'CONFIRM') refs.add(it.d); }));
TOOLS.forEach(t => { if (t.d && t.d !== 'CONFIRM') refs.add(t.d); });
[...refs].forEach(r => { if (!ids.has(r)) bad('MENU/TOOL', 'dangling reference: ' + r); });

console.log('dialogs:', ids.size, ' tabs:', tabs, ' fields:', fields,
            ' tables:', tables, ' menus:', MENUS.length, ' toolbar items:', TOOLS.length);
console.log('unreachable dialogs:', [...ids].filter(i => !refs.has(i)).join(', ') || '(none)');

// --- render pass: actually run the dialog renderer for every id -------------
if (typeof ctx.__renderAll === 'function') {
  const renderErrs = ctx.__renderAll();
  if (renderErrs.length) {
    renderErrs.forEach(e => console.log('  RENDER FAIL ' + e));
    errs += renderErrs.length;
  } else {
    console.log('render pass:', ids.size + 1, 'views rendered without error');
  }
} else {
  bad('SCRIPT', 'renderDialog not reachable');
}

console.log(errs ? ('=== ' + errs + ' PROBLEMS ===') : '=== ALL DIALOGS STRUCTURALLY VALID ===');
process.exit(errs ? 1 : 0);

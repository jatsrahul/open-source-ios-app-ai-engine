// AI Engine app: shows which AI the store apps use, installs / switches / removes the shared model,
// and moves to a newer recommended model safely. All logic lives in engine.js; this file is UI.
import { OssAI } from '@oss/ai'
import { App } from '@capacitor/app'
import { Network } from '@capacitor/network'
import './styles.css'
import {
  APPLE_STATES, fetchCatalog, formatBytes, installAndActivate, isDownloadable, migrate, migrationPlan,
  ramCheck, selfTest, shouldAutoUpdate, spaceCheck
} from './engine.js'

const TABS = ['status', 'models', 'settings']
const state = {
  tab: TABS.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'status',
  status: null,
  device: null,
  prefs: { mode: 'auto', autoUpdate: false },
  installed: [],
  catalog: null,
  catalogError: '',
  busy: null, // { id, stage, received, total }
  notice: null, // { kind: 'ok' | 'error', text }
  test: null, // { running, result }
  autoTried: false
}

const $app = document.getElementById('app')
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]))

// ---------------------------------------------------------------- data

async function refresh({ catalog = false } = {}) {
  const [status, device, prefs, inst] = await Promise.all([
    OssAI.status(), OssAI.deviceInfo(), OssAI.getPrefs(), OssAI.listInstalled()
  ])
  Object.assign(state, { status, device, prefs, installed: inst.models || [] })
  if (catalog || !state.catalog) {
    try {
      state.catalog = await fetchCatalog()
      state.catalogError = ''
    } catch (e) {
      state.catalogError = navigator.onLine === false ? 'You are offline. Installed models still work.' : e.message
    }
  }
  render()
}

async function maybeAutoUpdate() {
  const plan = migrationPlan(state.catalog, state.installed)
  let network = null
  try { network = await Network.getStatus() } catch { /* web */ }
  if (shouldAutoUpdate({ prefs: state.prefs, network, plan, busy: state.busy })) {
    await runMigration(plan, { auto: true })
  }
}

// ---------------------------------------------------------------- actions

function setBusy(b) { state.busy = b; render() }
function notify(kind, text) { state.notice = { kind, text }; render() }

async function runInstall(model, { removeAfter = null, auto = false } = {}) {
  const space = spaceCheck(model, state.device)
  if (!space.ok) {
    notify('error', `Not enough free space: ${model.name} needs about ${formatBytes(space.needBytes)} free.`)
    return
  }
  state.notice = null
  setBusy({ id: model.id, stage: 'download', received: 0, total: model.sizeBytes || 0 })
  try {
    const opts = { onStage: stage => setBusy({ ...state.busy, stage }) }
    const test = removeAfter
      ? await migrate(OssAI, { from: { id: removeAfter }, to: model }, opts)
      : await installAndActivate(OssAI, model, opts)
    const avg = Math.round(test.results.reduce((s, r) => s + r.ms, 0) / test.results.length)
    notify('ok', `${model.name} is ready${auto ? ' (updated automatically on Wi-Fi)' : ''}. Answers in about ${(avg / 1000).toFixed(1)} s.`)
  } catch (e) {
    const raw = e?.code === 'CANCELLED' || /cancel/i.test(e?.message || '') ? 'Download cancelled. Nothing changed.' : String(e?.message || e)
    const msg = /[.!?]$/.test(raw) ? raw : `${raw}.`
    notify('error', removeAfter ? `${msg} You keep the current model.` : msg)
  } finally {
    state.busy = null
    await refresh()
  }
}

function runMigration(plan, opts = {}) {
  return runInstall(plan.to, { removeAfter: plan.from.id, ...opts })
}

async function runTest() {
  state.test = { running: true, result: null }
  render()
  const result = await selfTest(OssAI)
  state.test = { running: false, result }
  render()
}

const actions = {
  tab: el => { state.tab = el.dataset.tab; render() },
  install: el => {
    const m = state.catalog.models.find(x => x.id === el.dataset.id)
    const active = state.installed.find(x => x.active)
    // Installing a new tier while another is active replaces it only after it passes the self-test.
    return runInstall(m, { removeAfter: active && active.id !== m.id && el.dataset.replace === '1' ? active.id : null })
  },
  activate: async el => {
    await OssAI.activate({ id: el.dataset.id })
    notify('ok', 'Switched. Your store apps use this model from their next message.')
    await refresh()
  },
  remove: async el => {
    if (!confirm('Remove this model from the iPhone? Store apps fall back to Apple Intelligence, or no AI.')) return
    await OssAI.remove({ id: el.dataset.id })
    await refresh()
  },
  cancel: () => OssAI.cancelDownload(),
  migrate: () => runMigration(migrationPlan(state.catalog, state.installed)),
  mode: async el => {
    await OssAI.setPrefs({ mode: el.dataset.mode })
    await refresh()
  },
  autoUpdate: async el => {
    await OssAI.setPrefs({ autoUpdate: el.checked })
    await refresh()
  },
  test: () => runTest(),
  reload: () => refresh({ catalog: true }),
  dismiss: () => { state.notice = null; render() }
}

$app.addEventListener('click', e => {
  const el = e.target.closest('[data-action]')
  if (!el || el.tagName === 'INPUT') return
  e.preventDefault()
  Promise.resolve(actions[el.dataset.action]?.(el)).catch(err => notify('error', err.message))
})
$app.addEventListener('change', e => {
  const el = e.target.closest('input[data-action]')
  if (el) Promise.resolve(actions[el.dataset.action]?.(el)).catch(err => notify('error', err.message))
})

OssAI.addListener('downloadProgress', p => {
  if (!state.busy) return
  state.busy = { ...state.busy, received: p.received, total: p.total || state.busy.total }
  renderProgress()
})

App.addListener('resume', () => refresh().then(maybeAutoUpdate).catch(() => {}))

// ---------------------------------------------------------------- views

function engineCard() {
  const s = state.status
  if (!s) return '<section class="card hero skeleton"></section>'
  const look = {
    apple: { cls: 'apple', title: 'Apple Intelligence', sub: 'Built into iOS. 0 MB.' },
    gguf: { cls: 'gguf', title: s.modelName || 'Downloaded model', sub: 'Runs on this iPhone, offline.' },
    none: { cls: 'none', title: 'No AI yet', sub: 'Install the Standard model to turn AI on.' }
  }[s.engine] || { cls: 'none', title: 'No AI yet', sub: '' }
  return `
  <section class="card hero ${look.cls}">
    <div class="hero-top">
      <span class="dot"></span>
      <span class="eyebrow">Your store apps use</span>
    </div>
    <h2>${esc(look.title)}</h2>
    <p class="sub">${esc(look.sub)}</p>
    <p class="why">${esc(s.reason || '')}</p>
    ${s.engine === 'none' ? installCta() : `<button class="ghost" data-action="test">${state.test?.running ? 'Testing\u2026' : 'Test the AI'}</button>`}
    ${testResult()}
  </section>`
}

/** On the Status screen when nothing answers yet: install the recommended model right here. */
function installCta() {
  const rec = state.catalog?.models?.find(m => m.id === state.catalog.recommended)
  if (!rec) return ''
  if (state.busy && state.busy.id === rec.id) return progressBlock()
  if (!isDownloadable(rec)) return '<p class="hint">The Standard model is being prepared. Check back soon.</p>'
  return `<button class="primary" data-action="install" data-id="${esc(rec.id)}" ${state.busy ? 'disabled' : ''}>
    Install ${esc(rec.name)}${rec.sizeBytes ? ` \u00b7 ${formatBytes(rec.sizeBytes)}` : ''}</button>`
}

function testResult() {
  const r = state.test?.result
  if (!r) return ''
  return `<ul class="tests">${r.results.map(t => `
    <li class="${t.validJson ? 'pass' : 'fail'}">
      <span>${esc(t.prompt)}</span>
      <span>${t.validJson ? (t.actionOk ? 'understood' : 'answered') : 'failed'} \u00b7 ${(t.ms / 1000).toFixed(1)} s</span>
    </li>`).join('')}</ul>`
}

function appleCard() {
  const st = state.status?.appleState || 'unsupportedOS'
  const a = APPLE_STATES[st] || APPLE_STATES.unsupportedOS
  return `
  <section class="card">
    <div class="row-title"><span class="badge ${st === 'available' ? 'good' : 'muted'}">Apple Intelligence</span></div>
    <h3>${esc(a.title)}</h3>
    <p>${esc(a.text)}</p>
  </section>`
}

function sharedCard() {
  const s = state.status
  const d = state.device
  if (!s || !d) return ''
  return `
  <section class="card facts">
    <div><span>Sharing</span><b>${s.shared ? 'All your store apps' : 'Only this app'}</b></div>
    ${s.shared ? '' : '<p class="hint">Install the store apps inside LiveContainer so they can share one model.</p>'}
    <div><span>iPhone</span><b>${esc(d.model)} \u00b7 iOS ${esc(d.iosVersion)}</b></div>
    <div><span>Memory</span><b>${d.ramGB} GB</b></div>
    <div><span>Free space</span><b>${d.freeDiskGB} GB</b></div>
  </section>`
}

function migrationCard() {
  const plan = migrationPlan(state.catalog, state.installed)
  if (!plan) return ''
  const busy = state.busy && state.busy.id === plan.to.id
  return `
  <section class="card migrate">
    <span class="badge new">New model</span>
    <h3>${plan.from.name === plan.to.name ? `A new ${esc(plan.to.name)} model is ready` : `We are moving to ${esc(plan.to.name)}`}</h3>
    <p>${esc(plan.to.description || '')}</p>
    <p class="hint">Downloads ${formatBytes(plan.to.sizeBytes)}, checks it, tests it, then switches and deletes the
    old one. If anything fails you keep the current model.</p>
    ${busy ? progressBlock() : `<button class="primary" data-action="migrate" ${state.busy ? 'disabled' : ''}>Update now</button>`}
  </section>`
}

const STAGES = { download: 'Downloading', test: 'Testing', activate: 'Switching', cleanup: 'Cleaning up', done: 'Done' }

function progressBlock() {
  const b = state.busy
  const pct = b.total ? Math.min(100, Math.round((b.received / b.total) * 100)) : 0
  const label = b.stage === 'download'
    ? `${STAGES.download} ${b.total ? `${formatBytes(b.received)} of ${formatBytes(b.total)}` : ''}`
    : STAGES[b.stage] || ''
  return `
  <div class="progress" data-progress>
    <div class="bar"><i style="width:${b.stage === 'download' ? pct : 100}%"></i></div>
    <div class="progress-row"><span data-progress-label>${esc(label)}</span>
    ${b.stage === 'download' ? '<button class="link" data-action="cancel">Cancel</button>' : ''}</div>
  </div>`
}

function renderProgress() {
  const el = document.querySelector('[data-progress]')
  if (!el) return render()
  el.outerHTML = progressBlock()
}

function modelCard(m) {
  const inst = state.installed.find(x => x.id === m.id)
  const isActive = !!inst?.active
  const ram = ramCheck(m, state.device)
  const busy = state.busy && state.busy.id === m.id
  const isRec = m.id === state.catalog.recommended
  const active = state.installed.find(x => x.active)
  const plan = migrationPlan(state.catalog, state.installed)
  let buttons = ''
  if (busy) buttons = progressBlock()
  else if (plan && plan.to.id === m.id) buttons = '<span class="badge new">Update ready above</span>'
  else if (isActive) buttons = `<span class="badge good">In use</span> <button class="link danger" data-action="remove" data-id="${esc(m.id)}">Remove</button>`
  else if (inst) buttons = `<button class="primary" data-action="activate" data-id="${esc(m.id)}">Use this model</button> <button class="link danger" data-action="remove" data-id="${esc(m.id)}">Remove</button>`
  else if (!isDownloadable(m)) buttons = '<span class="badge muted">Coming later</span>'
  else buttons = `<button class="primary" data-action="install" data-id="${esc(m.id)}" data-replace="${active ? 1 : 0}" ${state.busy ? 'disabled' : ''}>
      ${active ? 'Install and switch' : 'Install'}${m.sizeBytes ? ` \u00b7 ${formatBytes(m.sizeBytes)}` : ''}</button>`
  return `
  <article class="card model ${m.tier}">
    <div class="row-title">
      <span class="badge tier">${esc(m.name)}</span>
      ${isRec ? '<span class="badge rec">Recommended</span>' : ''}
    </div>
    <p>${esc(m.description || '')}</p>
    <div class="specs">
      <span>${m.sizeBytes ? formatBytes(m.sizeBytes) : esc(m.approxSize || '')}</span>
      <span class="${ram.ok ? '' : 'warn'}">${m.minRamGB ? `${m.minRamGB} GB RAM` : ''}${ram.ok ? '' : ' \u00b7 more than this iPhone has'}</span>
      <span>${esc(m.license || '')}</span>
    </div>
    <div class="actions">${buttons}</div>
  </article>`
}

function extraInstalled() {
  const known = new Set((state.catalog?.models || []).map(m => m.id))
  return state.installed.filter(m => !known.has(m.id)).map(m => `
    <article class="card model">
      <div class="row-title"><span class="badge tier">${esc(m.name || m.id)}</span>${m.active ? '<span class="badge good">In use</span>' : ''}</div>
      <div class="specs"><span>${esc(m.id)}</span><span>${formatBytes(m.sizeBytes)}</span><span>No longer offered</span></div>
      <div class="actions">${m.active ? '' : `<button class="primary" data-action="activate" data-id="${esc(m.id)}">Use this model</button>`}
      <button class="link danger" data-action="remove" data-id="${esc(m.id)}">Remove</button></div>
    </article>`).join('')
}

function modelsView() {
  const c = state.catalog
  return `
  ${migrationCard()}
  <p class="lead">One model serves every store app. Apple Intelligence is used first when it is on; these are for iPhones without it, or if you prefer a downloaded model.</p>
  ${c ? c.models.map(modelCard).join('') : ''}
  ${extraInstalled()}
  ${state.catalogError ? `<section class="card"><p>${esc(state.catalogError)}</p><button class="ghost" data-action="reload">Try again</button></section>` : ''}`
}

function settingsView() {
  const mode = state.prefs.mode
  const opt = (v, title, sub) => `
    <button class="choice ${mode === v ? 'on' : ''}" data-action="mode" data-mode="${v}">
      <b>${title}</b><span>${sub}</span></button>`
  return `
  <section class="card">
    <h3>Which AI to use</h3>
    <div class="choices">
      ${opt('auto', 'Automatic', 'Apple Intelligence when it is on, otherwise the downloaded model.')}
      ${opt('apple', 'Apple Intelligence only', 'Never use a downloaded model.')}
      ${opt('gguf', 'Downloaded model only', 'Even when Apple Intelligence is on.')}
    </div>
  </section>
  <section class="card">
    <label class="toggle">
      <span><b>Update AI automatically on Wi-Fi</b><br><small>When a new model is published, AI Engine moves to it the next time you open it on Wi-Fi.</small></span>
      <input type="checkbox" data-action="autoUpdate" ${state.prefs.autoUpdate ? 'checked' : ''}>
    </label>
  </section>
  <section class="card how">
    <h3>How this works</h3>
    <ul>
      <li><b>One model for all your store apps.</b> Gym, Fuel and the others use the same AI, so it is downloaded once and never twice.</li>
      <li><b>Nothing leaves your iPhone.</b> No account, no server, no API key. Messages and data stay on the phone; the model keeps nothing.</li>
      <li><b>Apple Intelligence first.</b> If your iPhone has it switched on, it is used: 0 MB extra. Otherwise the Standard model (about 250 MB) runs offline.</li>
      <li><b>Safe updates.</b> A new model is downloaded, checked, tested on three phrases and only then switched on. The old one is deleted last; if anything fails you keep it.</li>
      <li><b>You stay in control.</b> Store apps always show what the AI wants to change and wait for you to tap Apply, with Undo.</li>
    </ul>
  </section>`
}

function noticeBar() {
  const n = state.notice
  if (!n) return ''
  return `<div class="notice ${n.kind}" data-action="dismiss">${esc(n.text)}</div>`
}

function render() {
  const tab = state.tab
  const body = tab === 'models' ? modelsView() : tab === 'settings' ? settingsView() : `${engineCard()}${migrationCard()}${appleCard()}${sharedCard()}`
  $app.innerHTML = `
  <header>
    <div class="brand"><img src="./icon.png" alt=""><h1>AI Engine</h1></div>
  </header>
  ${noticeBar()}
  <main>${body}</main>
  <nav class="tabs">
    ${[['status', 'Status'], ['models', 'Models'], ['settings', 'Settings']].map(([k, label]) =>
      `<button class="${tab === k ? 'on' : ''}" data-action="tab" data-tab="${k}">${label}</button>`).join('')}
  </nav>`
}

// ---------------------------------------------------------------- start

render()
refresh({ catalog: true })
  .then(maybeAutoUpdate)
  .catch(e => notify('error', e.message))

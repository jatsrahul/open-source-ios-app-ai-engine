// AI Engine logic without any UI: catalog, install, self-test, migration. Unit-tested in engine.test.js.
import { buildSystemPrompt, parseAnswer } from './lib/oss-ai-core.js'

export const MODELS_URL =
  'https://raw.githubusercontent.com/jatsrahul/open-source-ios-app-ai-engine/main/models/models.json'

/** Room kept free on top of the model itself (the file is staged next to its final place). */
export const DISK_SLACK_BYTES = 200 * 1024 * 1024

// ---------------------------------------------------------------- catalog

export async function fetchCatalog(fetchFn = fetch) {
  const res = await fetchFn(`${MODELS_URL}?t=${Date.now()}`, { cache: 'no-store' })
  if (!res.ok) throw new Error(`Could not load the model list (HTTP ${res.status}).`)
  const json = await res.json()
  if (!json || !Array.isArray(json.models)) throw new Error('The model list is not readable.')
  return json
}

/** A catalog entry can be installed only once training has published its file and checksum. */
export function isDownloadable(m) {
  return !!(m && m.available !== false && m.engine === 'gguf' && m.url && m.file && /^[0-9a-f]{64}$/i.test(m.sha256 || ''))
}

export function recommended(catalog) {
  return catalog?.models?.find(m => m.id === catalog.recommended) || null
}

/**
 * Migration needed when the active model is not the recommended one (AI_CONTRACT §6).
 * Nothing to migrate when no model is active (then it is a normal install), when the new one is not
 * published yet, or when the person chose another tier on purpose (e.g. Large): only an older model
 * of the same tier, or one no longer listed, is moved.
 */
export function migrationPlan(catalog, installed) {
  const to = recommended(catalog)
  const from = (installed || []).find(m => m.active)
  if (!to || !from || from.id === to.id || !isDownloadable(to)) return null
  const fromEntry = catalog.models.find(m => m.id === from.id)
  if (fromEntry && fromEntry.tier !== to.tier) return null
  return { from, to }
}

export function spaceCheck(model, device) {
  const need = (model.sizeBytes || 0) + DISK_SLACK_BYTES
  const free = (device?.freeDiskGB || 0) * 1024 ** 3
  return { ok: !device || !device.freeDiskGB || free >= need, needBytes: need, freeBytes: free }
}

export function ramCheck(model, device) {
  if (!device?.ramGB || !model.minRamGB) return { ok: true }
  // ProcessInfo reports a little under the marketing number (a 6 GB iPhone shows ~5.6).
  return { ok: device.ramGB + 0.5 >= model.minRamGB }
}

// ---------------------------------------------------------------- self-test

/** Tiny tool list for the self-test: different from any app, so it checks the protocol itself. */
export const SELF_TEST_TOOLS = [
  { name: 'log_water', description: 'Log water the user drank', params: { ml: { type: 'number', required: true, min: 0 }, date: { type: 'date' } } },
  { name: 'add_note', description: 'Save a short note', params: { text: { type: 'string', required: true } } }
]

export const SELF_TEST_PHRASES = [
  { prompt: 'I drank 500 ml of water', expect: 'log_water' },
  { prompt: 'note: call the plumber', expect: 'add_note' },
  { prompt: 'hi, what can you do?', expect: null }
]

/**
 * Runs the 3 phrases. Passes when every answer is valid JSON (AI_CONTRACT §6); whether the right
 * action came back is reported too, for the user's information.
 * `modelId` runs an installed model that is not active yet; `engine` forces 'apple' or 'gguf'.
 */
export async function selfTest(ai, { modelId, engine, today = new Date() } = {}) {
  const system = buildSystemPrompt({ app: 'AI Engine', tools: SELF_TEST_TOOLS, today })
  const results = []
  for (const t of SELF_TEST_PHRASES) {
    const started = Date.now()
    let text = ''
    let error = ''
    try {
      const r = await ai.generate({ system, prompt: t.prompt, maxTokens: 160, temperature: 0, ...(modelId ? { modelId } : {}), ...(engine ? { engine } : {}) })
      text = r?.text || ''
    } catch (e) {
      error = e?.message || String(e)
    }
    const parsed = error ? null : parseAnswer(text, SELF_TEST_TOOLS)
    // The protocol's shape, not just any object somewhere in the text.
    const validJson = !!parsed && Array.isArray(parsed.raw?.actions) && typeof parsed.raw?.reply === 'string'

    const actionOk = validJson && (t.expect ? parsed.actions.some(a => a.name === t.expect) : parsed.actions.length === 0)
    results.push({ prompt: t.prompt, validJson, actionOk, ms: Date.now() - started, error, text })
  }
  return { pass: results.every(r => r.validJson), results }
}

// ---------------------------------------------------------------- install / migrate

function downloadArgs(m) {
  return { id: m.id, url: m.url, sha256: m.sha256, sizeBytes: m.sizeBytes || 0, file: m.file, name: m.name }
}

/**
 * Download → (native) verify sha256 → self-test → activate. On a failed self-test the new file is
 * removed and nothing else changes. `onStage(stage)` gets download | test | activate | cleanup | done.
 */
export async function installAndActivate(ai, model, { onStage = () => {}, removeAfter = null } = {}) {
  onStage('download')
  await ai.download(downloadArgs(model))
  onStage('test')
  const test = await selfTest(ai, { modelId: model.id })
  if (!test.pass) {
    await ai.remove({ id: model.id }).catch(() => {})
    const err = new Error('The new model did not pass its self-test, so nothing was changed.')
    err.test = test
    throw err
  }
  onStage('activate')
  await ai.activate({ id: model.id })
  if (removeAfter && removeAfter !== model.id) {
    onStage('cleanup')
    // The old file is only deleted once the new model is active; a failure here costs disk space, nothing else.
    await ai.remove({ id: removeAfter }).catch(() => {})
  }
  onStage('done')
  return test
}

/** Move from the active model to the recommended one; any failure keeps the old one active. */
export function migrate(ai, plan, opts = {}) {
  return installAndActivate(ai, plan.to, { ...opts, removeAfter: plan.from.id })
}

/** Auto-update on open: only on Wi-Fi, only when switched on, only when a migration is due. */
export function shouldAutoUpdate({ prefs, network, plan, busy }) {
  return !!(prefs?.autoUpdate && network?.connectionType === 'wifi' && plan && !busy)
}

// ---------------------------------------------------------------- words

export const APPLE_STATES = {
  available: {
    title: 'Apple Intelligence is on',
    text: 'Your iPhone has Apple\u2019s own model built in. Nothing to download, and it keeps improving with iOS updates.'
  },
  deviceNotEligible: {
    title: 'Not available on this iPhone',
    text: 'Apple Intelligence needs an iPhone 15 Pro or newer. The Standard model runs on this iPhone instead, offline.'
  },
  appleIntelligenceNotEnabled: {
    title: 'Apple Intelligence is switched off',
    text: 'Turn it on in Settings \u203a Apple Intelligence & Siri, then come back here. Or use the Standard model.'
  },
  modelNotReady: {
    title: 'Apple Intelligence is still getting ready',
    text: 'Apple is downloading its model. Keep the iPhone on Wi-Fi and charging; it can take a while. The Standard model works meanwhile.'
  },
  unsupportedOS: {
    title: 'Apple Intelligence needs iOS 26',
    text: 'Update iOS to use Apple\u2019s built-in model, or use the Standard model.'
  }
}

export function formatBytes(n) {
  if (!n) return ''
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)} GB`
  return `${Math.round(n / 1e6)} MB`
}

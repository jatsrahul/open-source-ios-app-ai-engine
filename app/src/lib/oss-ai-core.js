// Origin: Open Source App Store shared core, shared/oss-ai-core.js (CORE_VERSION 1), copied unchanged below.
// Every store app carries the same copy; edit the shared original, never this file. training/ ports
// buildSystemPrompt() to Python and tests that both produce the same text.
// oss-ai-core.js — shared by every Open Source App Store app (Gym, Fuel, AI Engine's self-test).
// Pure JS, no dependencies. Turns an app's tool list into the system text the model sees, and the
// model's answer into validated actions. The same text is used to build the fine-tuning data, so
// training and the phone always agree. See AI_CONTRACT.md §4.
//
// A tool: { name, description, params: { argName: { type, desc?, enum?, required?, min?, max? } } }
//   type: 'string' | 'number' | 'integer' | 'boolean' | 'date' (YYYY-MM-DD) | 'time' (HH:MM) | 'array' | 'object'

export const CORE_VERSION = 1

const WEEKDAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']

export function isoDate(d) {
  const p = n => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`
}

function toolLine(t) {
  const args = Object.entries(t.params || {}).map(([k, p]) => {
    let s = `${k}${p.required ? '' : '?'}:${p.type}`
    if (p.enum) s += `(${p.enum.join('|')})`
    return s
  })
  return `- ${t.name}(${args.join(', ')}): ${t.description}`
}

/**
 * The system text. Keep it short: the 270M model reads it on every message.
 * @param {{app:string, today?:Date, tools:Array, context?:string, memory?:string}} o
 */
export function buildSystemPrompt(o) {
  const today = o.today || new Date()
  const lines = [
    `You are the assistant inside the ${o.app} app. Answer with one JSON object only:`,
    '{"reply":"<one short sentence>","actions":[{"name":"<tool>","args":{...}}]}',
    `Today is ${isoDate(today)} (${WEEKDAYS[today.getDay()]}). Use YYYY-MM-DD dates. "From today" means from ${isoDate(today)}; never change past days unless asked.`,
    'Use only these tools; use none ("actions":[]) when the message needs no change:',
    ...o.tools.map(toolLine)
  ]
  if (o.memory) lines.push(`Remembered: ${o.memory}`)
  if (o.context) lines.push(`Screen: ${o.context}`)
  return lines.join('\n')
}

/** Pull the first balanced JSON object out of a model answer (handles ```json fences and chatter). */
export function extractJson(text) {
  if (typeof text !== 'string') return null
  const s = text.replace(/```(?:json)?/gi, '')
  let start = s.indexOf('{')
  while (start >= 0) {
    let depth = 0, inStr = false, esc = false
    for (let i = start; i < s.length; i++) {
      const c = s[i]
      if (inStr) {
        if (esc) esc = false
        else if (c === '\\') esc = true
        else if (c === '"') inStr = false
        continue
      }
      if (c === '"') inStr = true
      else if (c === '{') depth++
      else if (c === '}') {
        depth--
        if (depth === 0) {
          try { return JSON.parse(s.slice(start, i + 1)) } catch { break }
        }
      }
    }
    start = s.indexOf('{', start + 1)
  }
  return null
}

const DATE_RE = /^\d{4}-\d{2}-\d{2}$/
const TIME_RE = /^([01]?\d|2[0-3]):[0-5]\d$/

function coerce(v, p) {
  switch (p.type) {
    case 'number': { const n = typeof v === 'string' ? parseFloat(v) : v; return Number.isFinite(n) ? n : undefined }
    case 'integer': { const n = typeof v === 'string' ? parseInt(v, 10) : v; return Number.isInteger(n) ? n : (Number.isFinite(n) ? Math.round(n) : undefined) }
    case 'boolean': return typeof v === 'boolean' ? v : v === 'true' ? true : v === 'false' ? false : undefined
    case 'date': return typeof v === 'string' && DATE_RE.test(v) && !Number.isNaN(Date.parse(v)) ? v : undefined
    case 'time': return typeof v === 'string' && TIME_RE.test(v) ? v.padStart(5, '0') : undefined
    case 'array': return Array.isArray(v) ? v : undefined
    case 'object': return v && typeof v === 'object' && !Array.isArray(v) ? v : undefined
    default: return v == null ? undefined : String(v).trim()
  }
}

/**
 * Check one action against the tools. Returns { ok:true, action:{name,args} } with args coerced,
 * or { ok:false, error }.
 */
export function validateAction(action, tools) {
  if (!action || typeof action.name !== 'string') return { ok: false, error: 'missing tool name' }
  const tool = tools.find(t => t.name === action.name)
  if (!tool) return { ok: false, error: `unknown tool ${action.name}` }
  const raw = action.args && typeof action.args === 'object' ? action.args : {}
  const args = {}
  for (const [k, p] of Object.entries(tool.params || {})) {
    if (raw[k] === undefined || raw[k] === null || raw[k] === '') {
      if (p.required) return { ok: false, error: `${action.name}: ${k} is required` }
      continue
    }
    const v = coerce(raw[k], p)
    if (v === undefined) return { ok: false, error: `${action.name}: ${k} should be ${p.type}` }
    if (p.enum && !p.enum.includes(v)) return { ok: false, error: `${action.name}: ${k} must be one of ${p.enum.join(', ')}` }
    if (typeof v === 'number' && ((p.min != null && v < p.min) || (p.max != null && v > p.max)))
      return { ok: false, error: `${action.name}: ${k} out of range` }
    args[k] = v
  }
  return { ok: true, action: { name: tool.name, args } }
}

/** Parse a whole model answer: { reply, actions (valid ones), errors, raw } or null if no JSON. */
export function parseAnswer(text, tools) {
  const j = extractJson(text)
  if (!j || typeof j !== 'object') return null
  const list = Array.isArray(j.actions) ? j.actions : (j.name ? [j] : [])
  const actions = [], errors = []
  for (const a of list) {
    const r = validateAction(a, tools)
    if (r.ok) actions.push(r.action); else errors.push(r.error)
  }
  return { reply: typeof j.reply === 'string' ? j.reply.trim() : '', actions, errors, raw: j }
}

/**
 * Ask the model. `ai` is the OssAI plugin (or any object with generate({system,prompt})).
 * One retry with a stricter nudge when the answer isn't usable JSON.
 */
export async function ask(ai, { app, tools, prompt, context, memory, today, maxTokens = 256 }) {
  const system = buildSystemPrompt({ app, tools, context, memory, today })
  let last = ''
  for (let attempt = 0; attempt < 2; attempt++) {
    const p = attempt === 0 ? prompt : `${prompt}\n(Answer with the JSON object only.)`
    const res = await ai.generate({ system, prompt: p, maxTokens, temperature: attempt === 0 ? 0.2 : 0 })
    last = res && res.text
    const parsed = parseAnswer(last, tools)
    if (parsed && (parsed.actions.length || parsed.reply)) return { ...parsed, engine: res.engine, ms: res.ms }
  }
  return { reply: '', actions: [], errors: ['The AI answer could not be read. Try rephrasing.'], raw: last }
}

/** Plain-language summary of an action for the confirm card, using each tool's optional `say(args)`. */
export function describe(action, tools) {
  const t = tools.find(x => x.name === action.name)
  if (t && typeof t.say === 'function') { try { return t.say(action.args) } catch { /* fall through */ } }
  const parts = Object.entries(action.args).map(([k, v]) => `${k}: ${typeof v === 'object' ? JSON.stringify(v) : v}`)
  return `${action.name.replace(/_/g, ' ')}${parts.length ? ' — ' + parts.join(', ') : ''}`
}

/** Tools as plain JSON (no functions) — exported by each app for the training-data generator. */
export function toolsForExport(tools) {
  return tools.map(({ name, description, params }) => ({ name, description, params }))
}

import { describe as d, it, expect } from 'vitest'
import { buildSystemPrompt, extractJson, validateAction, parseAnswer, ask, describe, isoDate } from './oss-ai-core.js'

const tools = [
  { name: 'log_count', description: 'Add to a count tracker', params: { tracker: { type: 'string', required: true }, amount: { type: 'number', required: true, min: 0 }, date: { type: 'date' } } },
  { name: 'start_tracker', description: 'Start a tracker', params: { name: { type: 'string', required: true }, kind: { type: 'string', enum: ['count', 'amount', 'check'], required: true }, from: { type: 'date' } }, say: a => `Start tracking ${a.name}` }
]
const today = new Date(2026, 11, 18)

d('oss-ai-core', () => {
  it('builds a compact system prompt with today and tools', () => {
    const s = buildSystemPrompt({ app: 'Fuel', today, tools, memory: 'shake = 536 kcal' })
    expect(s).toContain('Today is 2026-12-18 (Friday)')
    expect(s).toContain('- log_count(tracker:string, amount:number, date?:date): Add to a count tracker')
    expect(s).toContain('kind:string(count|amount|check)')
    expect(s).toContain('Remembered: shake = 536 kcal')
  })
  it('extracts JSON from fences and chatter, skipping broken objects', () => {
    expect(extractJson('Sure!\n```json\n{"reply":"ok","actions":[]}\n```')).toEqual({ reply: 'ok', actions: [] })
    expect(extractJson('{bad} then {"a":"}{"}')).toEqual({ a: '}{' })
    expect(extractJson('nothing')).toBe(null)
  })
  it('validates and coerces args', () => {
    expect(validateAction({ name: 'log_count', args: { tracker: 'Cigarettes', amount: '2' } }, tools))
      .toEqual({ ok: true, action: { name: 'log_count', args: { tracker: 'Cigarettes', amount: 2 } } })
    expect(validateAction({ name: 'log_count', args: { tracker: 'x', amount: -1 } }, tools).ok).toBe(false)
    expect(validateAction({ name: 'start_tracker', args: { name: 'x', kind: 'weird' } }, tools).ok).toBe(false)
    expect(validateAction({ name: 'nope', args: {} }, tools).ok).toBe(false)
    expect(validateAction({ name: 'log_count', args: { tracker: 'x', amount: 1, date: '2026-13-40' } }, tools).ok).toBe(false)
  })
  it('parses an answer, keeping valid actions and listing errors', () => {
    const r = parseAnswer('{"reply":"Done","actions":[{"name":"log_count","args":{"tracker":"Tea","amount":1}},{"name":"bad","args":{}}]}', tools)
    expect(r.actions).toHaveLength(1)
    expect(r.errors).toHaveLength(1)
    expect(r.reply).toBe('Done')
  })
  it('retries once when the first answer is not JSON', async () => {
    const answers = ['I think you smoked', '{"reply":"Logged 2","actions":[{"name":"log_count","args":{"tracker":"Cigarettes","amount":2}}]}']
    const ai = { generate: async () => ({ text: answers.shift(), engine: 'gguf', ms: 5 }) }
    const r = await ask(ai, { app: 'Fuel', tools, prompt: 'log 2 cigarettes', today })
    expect(r.actions[0].args.amount).toBe(2)
    expect(r.engine).toBe('gguf')
  })
  it('describes actions', () => {
    expect(describe({ name: 'start_tracker', args: { name: 'Water' } }, tools)).toBe('Start tracking Water')
    expect(describe({ name: 'log_count', args: { tracker: 'Tea', amount: 1 } }, tools)).toBe('log count — tracker: Tea, amount: 1')
    expect(isoDate(today)).toBe('2026-12-18')
  })
})

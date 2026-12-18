import { describe, it, expect } from 'vitest'
import {
  installAndActivate, isDownloadable, migrate, migrationPlan, ramCheck, selfTest, shouldAutoUpdate, spaceCheck
} from './engine.js'
import { OssAI } from '@oss/ai'
import catalogFile from '../../models/models.json'

const SHA = 'a'.repeat(64)
const std = { id: 'functiongemma-oss-v2', name: 'Standard', tier: 'standard', engine: 'gguf', file: 'v2.gguf', url: 'https://x/v2.gguf', sha256: SHA, sizeBytes: 250e6, minRamGB: 3 }
const catalog = { schema: 1, recommended: std.id, models: [std] }

/** Fake native plugin: records calls; `answers` decides what generate returns. */
function fakeAI({ answers = null, failDownload = false } = {}) {
  const calls = []
  const good = ['{"reply":"Logged 500 ml.","actions":[{"name":"log_water","args":{"ml":500}}]}',
    '{"reply":"Saved.","actions":[{"name":"add_note","args":{"text":"call the plumber"}}]}',
    '{"reply":"I log water and notes.","actions":[]}']
  const queue = answers ? [...answers] : [...good]
  return {
    calls,
    download: async a => { calls.push(['download', a.id]); if (failDownload) throw new Error('HTTP 404') },
    generate: async a => { calls.push(['generate', a.modelId || a.engine || '']); return { text: queue.shift() ?? '', engine: 'gguf', ms: 1 } },
    activate: async a => { calls.push(['activate', a.id]) },
    remove: async a => { calls.push(['remove', a.id]) }
  }
}

describe('catalog helpers', () => {
  it('only offers published models', () => {
    expect(isDownloadable(std)).toBe(true)
    expect(isDownloadable({ ...std, sha256: '' })).toBe(false)
    expect(isDownloadable({ ...std, available: false })).toBe(false)
  })
  it('plans a migration only when another model is active', () => {
    expect(migrationPlan(catalog, [])).toBe(null)
    expect(migrationPlan(catalog, [{ id: std.id, active: true }])).toBe(null)
    expect(migrationPlan(catalog, [{ id: 'functiongemma-oss-v1', active: true }])).toEqual({ from: { id: 'functiongemma-oss-v1', active: true }, to: std })
    expect(migrationPlan({ ...catalog, models: [{ ...std, sha256: '' }] }, [{ id: 'old', active: true }])).toBe(null)
    // someone who picked the Large tier is not pushed back to Standard
    const large = { ...std, id: 'gemma-4-e2b-oss-v1', tier: 'large' }
    expect(migrationPlan({ ...catalog, models: [std, large] }, [{ id: large.id, active: true }])).toBe(null)
    // an older Standard that is still listed is moved
    const v1 = { ...std, id: 'functiongemma-oss-v1' }
    expect(migrationPlan({ ...catalog, models: [std, v1] }, [{ id: v1.id, active: true }])?.to.id).toBe(std.id)
  })
  it('checks space and memory', () => {
    expect(spaceCheck(std, { freeDiskGB: 0.3 }).ok).toBe(false)
    expect(spaceCheck(std, { freeDiskGB: 5 }).ok).toBe(true)
    expect(ramCheck({ minRamGB: 8 }, { ramGB: 5.6 }).ok).toBe(false)
    expect(ramCheck({ minRamGB: 6 }, { ramGB: 5.6 }).ok).toBe(true)
  })
  it('auto-updates only on Wi-Fi with the setting on', () => {
    const plan = { from: {}, to: std }
    expect(shouldAutoUpdate({ prefs: { autoUpdate: true }, network: { connectionType: 'wifi' }, plan })).toBe(true)
    expect(shouldAutoUpdate({ prefs: { autoUpdate: true }, network: { connectionType: 'cellular' }, plan })).toBe(false)
    expect(shouldAutoUpdate({ prefs: { autoUpdate: false }, network: { connectionType: 'wifi' }, plan })).toBe(false)
    expect(shouldAutoUpdate({ prefs: { autoUpdate: true }, network: { connectionType: 'wifi' }, plan: null })).toBe(false)
  })
})

describe('self-test and migration', () => {
  it('passes when all three answers are JSON', async () => {
    const r = await selfTest(fakeAI(), { modelId: 'x' })
    expect(r.pass).toBe(true)
    expect(r.results.every(x => x.actionOk)).toBe(true)
  })
  it('fails when one answer is not JSON', async () => {
    const r = await selfTest(fakeAI({ answers: ['{"reply":"ok","actions":[]}', 'sorry, I cannot', '{"reply":"hi","actions":[]}'] }))
    expect(r.pass).toBe(false)
  })
  it('fails on a stray object that is not the protocol answer', async () => {
    const r = await selfTest(fakeAI({ answers: ['{"reply":"ok","actions":[]}', 'see {"date":"YYYY-MM-DD"}', '{"reply":"hi","actions":[]}'] }))
    expect(r.pass).toBe(false)
  })
  it('migrates: download, test the new model, activate, then delete the old one', async () => {
    const ai = fakeAI()
    await migrate(ai, { from: { id: 'old' }, to: std })
    expect(ai.calls.map(c => c[0])).toEqual(['download', 'generate', 'generate', 'generate', 'activate', 'remove'])
    expect(ai.calls.filter(c => c[0] === 'generate').every(c => c[1] === std.id)).toBe(true)
    expect(ai.calls.at(-1)).toEqual(['remove', 'old'])
  })
  it('keeps the old model when the new one fails its self-test', async () => {
    const ai = fakeAI({ answers: ['nope', 'nope', 'nope'] })
    await expect(migrate(ai, { from: { id: 'old' }, to: std })).rejects.toThrow(/self-test/)
    expect(ai.calls.some(c => c[0] === 'activate')).toBe(false)
    expect(ai.calls.at(-1)).toEqual(['remove', std.id])
  })
  it('keeps the old model when the download fails', async () => {
    const ai = fakeAI({ failDownload: true })
    await expect(installAndActivate(ai, std, { removeAfter: 'old' })).rejects.toThrow(/404/)
    expect(ai.calls).toEqual([['download', std.id]])
  })
})

describe('plugin web fallback and models.json', () => {
  it('reports no AI in a browser', async () => {
    const s = await OssAI.status()
    expect(s).toMatchObject({ available: false, engine: 'none' })
    await expect(OssAI.generate({ system: '', prompt: 'x' })).rejects.toThrow()
  })
  it('models.json follows AI_CONTRACT §6', () => {
    expect(catalogFile.schema).toBe(1)
    const rec = catalogFile.models.find(m => m.id === catalogFile.recommended)
    expect(rec).toMatchObject({ tier: 'standard', engine: 'gguf', file: `${rec.id}.Q4_K_M.gguf` })
    expect(rec.url).toBe(`https://github.com/jatsrahul/open-source-ios-app-ai-engine/releases/download/model-${rec.id}/${rec.file}`)
    for (const m of catalogFile.models) expect(Object.keys(m)).toEqual(expect.arrayContaining(['id', 'name', 'tier', 'engine', 'file', 'url', 'sha256', 'sizeBytes', 'minRamGB', 'license', 'description']))
  })
})

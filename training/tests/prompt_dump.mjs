// Prints buildSystemPrompt() from the JS core for every case in prompt_cases.json (used by
// test_prompt_parity.py). Usage: node prompt_dump.mjs <core.js> <cases.json> <fixtures dir>
import { readFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import { join, resolve } from 'node:path'

const [corePath, casesPath, fixturesDir] = process.argv.slice(2)
const { buildSystemPrompt } = await import(pathToFileURL(resolve(corePath)).href)
const { cases } = JSON.parse(readFileSync(casesPath, 'utf8'))
const out = cases.map(c => {
  const tools = typeof c.tools === 'string' ? JSON.parse(readFileSync(join(fixturesDir, c.tools), 'utf8')) : c.tools
  const [y, m, d] = c.date
  return buildSystemPrompt({ app: c.app, tools, today: new Date(y, m - 1, d), memory: c.memory ?? undefined, context: c.context ?? undefined })
})
process.stdout.write(JSON.stringify(out))

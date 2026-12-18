// @oss/ai — JS side of the OssAI Capacitor plugin (AI_CONTRACT.md §3).
// On iOS the native plugin answers. In a browser (vite dev, vitest) this web fallback reports
// that no AI is available, so apps show their normal "Get AI Engine" state.
import { registerPlugin, WebPlugin } from '@capacitor/core'

const NO_AI = 'On-device AI runs only in the iPhone app.'

export class OssAIWeb extends WebPlugin {
  async status() {
    return { available: false, engine: 'none', appleState: 'unsupportedOS', reason: NO_AI, shared: false }
  }
  async generate() { throw this.unavailable(NO_AI) }
  async ocr() { throw this.unavailable(NO_AI) }
  async openEngine() {
    if (typeof window !== 'undefined') window.open('https://jatsrahul.github.io/open-source-app-store/', '_blank')
  }
  async listInstalled() { return { models: [] } }
  async download() { throw this.unavailable(NO_AI) }
  async cancelDownload() {}
  async activate() { throw this.unavailable(NO_AI) }
  async remove() {}
  async getPrefs() { return { mode: 'auto', autoUpdate: false } }
  async setPrefs() {}
  async deviceInfo() { return { ramGB: 0, freeDiskGB: 0, iosVersion: '', model: 'web' } }
}

export const OssAI = registerPlugin('OssAI', { web: () => new OssAIWeb() })
export default OssAI

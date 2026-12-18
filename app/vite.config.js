import { defineConfig } from 'vite'

export default defineConfig({
  base: './',
  resolve: {
    // @oss/ai is a local link (../plugin); resolve its @capacitor/core from this app, not from ../plugin.
    dedupe: ['@capacitor/core']
  },
  build: { outDir: 'dist', target: 'es2022', sourcemap: false },
  test: { environment: 'node' }
})

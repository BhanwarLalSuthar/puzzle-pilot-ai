import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  build: {
    target: 'chrome116',
    rollupOptions: {
      input: { panel: 'panel.html', worker: 'src/worker.ts', content: 'src/content.ts' },
      output: { entryFileNames: '[name].js' },
    },
  },
})

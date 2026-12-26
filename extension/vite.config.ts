import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ mode }) => ({
  plugins: [react()],
  resolve: { dedupe: ['react', 'react-dom', 'lucide-react'] },
  worker: { format: 'es' },
  build: {
    target: 'chrome116',
    rollupOptions: {
      input: {
        panel: 'panel.html', worker: 'src/worker.ts', content: 'src/content.ts',
        demo: 'demo.html',
        ...(mode === 'release' ? {} : { diagnostic: 'diagnostic.html' }),
      },
      output: { entryFileNames: '[name].js' },
    },
  },
}))

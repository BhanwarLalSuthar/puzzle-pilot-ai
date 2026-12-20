import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, false, 'PUZZLEPILOT_')
  return {
    plugins: [react()],
    server: {
      host: '127.0.0.1',
      port: Number(env.PUZZLEPILOT_WEB_PORT ?? 5173),
      strictPort: true,
      cors: false,
      proxy: { '/api': 'http://127.0.0.1:' + Number(env.PUZZLEPILOT_API_PORT ?? 8000) },
    },
  }
})

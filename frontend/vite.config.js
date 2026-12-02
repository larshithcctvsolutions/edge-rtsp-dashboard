import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    port: 5050,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/ws': { target: 'ws://127.0.0.1:8000', ws: true },
      '/snapshots': 'http://127.0.0.1:8000',
      '/logo': 'http://127.0.0.1:8000',
    }
  },
  preview: {
    host: true,
    port: 5050,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/ws': { target: 'ws://127.0.0.1:8000', ws: true },
      '/snapshots': 'http://127.0.0.1:8000',
      '/logo': 'http://127.0.0.1:8000',
    }
  }
})

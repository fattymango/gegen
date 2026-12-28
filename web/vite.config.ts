import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// dev: the API runs on :8000 (python -m gegen.api), or set GEGEN_API
export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/api': process.env.GEGEN_API ?? 'http://127.0.0.1:8000' } },
})

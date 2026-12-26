import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 开发模式（npm run dev）时把 /api 与 /ws 代理到 FastAPI 后端 8000；
// 构建后（npm run build）由 FastAPI 直接托管 dist，不需要代理。
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/ws': { target: 'ws://127.0.0.1:8000', ws: true },
    },
  },
  build: { outDir: 'dist', emptyOutDir: true },
})

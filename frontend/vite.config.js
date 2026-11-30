import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // Local dev: proxy these backend paths to FastAPI running on :8000
      // api.js sends requests to '' (empty base) so paths are bare: /health, /predict, etc.
      '/health':     { target: 'http://localhost:8000', changeOrigin: true },
      '/predict':    { target: 'http://localhost:8000', changeOrigin: true },
      '/model-info': { target: 'http://localhost:8000', changeOrigin: true },
      '/docs':       { target: 'http://localhost:8000', changeOrigin: true },
    },
  },
  build: {
    // Warn if any chunk exceeds 1 MB (recharts + framer-motion are large)
    chunkSizeWarningLimit: 1000,
    rollupOptions: {
      output: {
        // Split vendor libs into separate chunks for better caching
        manualChunks: {
          'react-vendor':   ['react', 'react-dom'],
          'charts-vendor':  ['recharts'],
          'motion-vendor':  ['framer-motion'],
          'upload-vendor':  ['react-dropzone'],
        },
      },
    },
  },
})

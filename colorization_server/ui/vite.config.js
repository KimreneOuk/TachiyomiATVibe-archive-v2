import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// https://vite.dev/config/
// Dev-only proxy: lets the dev UI read status/catalog from the live local
// backend. Generation stays operator-initiated; nothing here touches the
// backend process.
export default defineConfig({
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8760',
    },
  },
  plugins: [
    react(),
    tailwindcss(),
  ],
})


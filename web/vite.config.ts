import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react-swc';
import path from 'path';

/** Where `npm run preview` forwards API calls: a production build talks to the page's own origin. */
const SERVICE = process.env.SERVICE_URL ?? 'http://localhost:8180';
const toService = { target: SERVICE, changeOrigin: true };

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    port: 5180,
    strictPort: true,
  },
  preview: {
    port: 5180,
    strictPort: true,
    proxy: { '/api': toService, '/health': toService, '/media': toService },
  },
});

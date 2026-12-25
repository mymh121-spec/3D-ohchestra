import path from 'node:path';
import tailwindcss from '@tailwindcss/postcss';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, '.'),
    },
  },
  optimizeDeps: {
    include: ['flatbuffers', '@litertjs/core'],
  },
  css: {
    postcss: {
      plugins: [tailwindcss()],
    },
  },
  server: {
    port: 3000,
    watch: {
      ignored: [
        '**/public/mediapipe/**',
        '**/public/litert/**',
        '**/work/**',
        '**/test-results/**',
      ],
    },
  },
  preview: {
    port: 3000,
  },
});

import { defineConfig } from 'vite';
import { pages, names } from './scripts/pages.mjs';

// Relative asset paths, so the build works at a domain root and under /llama.blood/ alike.
export default defineConfig({
  base: './',
  plugins: [pages()],
  build: { target: 'es2022', assetsInlineLimit: 2048, rollupOptions: { input: names.map((n) => `${n}.html`) } },
});

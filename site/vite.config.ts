import { copyFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { defineConfig } from "vite";

const outDir = join(import.meta.dirname, "../site-dist");

// The site imports the built package (../dist, `npm run build`), like an app
// importing colmap-wasm would; its worker and .wasm resolve via import.meta.url.
export default defineConfig({
  root: import.meta.dirname,
  // e.g. "/colmap-wasm/" when served from GitHub Pages
  base: process.env.SITE_BASE ?? "/",
  build: { outDir, emptyOutDir: true, target: "es2022" },
  server: { port: 5180, fs: { allow: [".."] } },
  plugins: [
    {
      // The raw Emscripten module under pkg/, for apps that vendor the package sources.
      name: "copy-wasm-module",
      apply: "build",
      closeBundle() {
        mkdirSync(join(outDir, "pkg"), { recursive: true });
        for (const f of ["colmap.mjs", "colmap.wasm", "colmap.d.mts"]) {
          try {
            copyFileSync(join(import.meta.dirname, "../wasm", f), join(outDir, "pkg", f));
          } catch {
            // no wasm build (type-check stub only)
          }
        }
      },
    },
  ],
});

# colmap-wasm (ViewerStudio fork) — notes for Claude Code

Fork of github.com/obraia/colmap-wasm (BSD-3-Clause): COLMAP 4.2.1 + global mapper compiled to WebAssembly.
Branch `viewerstudio` (default) = what ViewerStudio ships (Pages demo https://thomaspurviance123-a11y.github.io/colmap-wasm/,
raw module under `/pkg/`).

## Rules (owner)
- Reply in German; small focused commits as `KcUp <238320638+thomaspurviance123-a11y@users.noreply.github.com>`.
- Upstream PRs to obraia/colmap-wasm only after the owner's OK, no AI mention in PR text.
- Keep results identical to sequential COLMAP (same seed → same points); verify on the owner's 378-photo ScanV2 set
  (expected 378/378 cameras, ~66.8–66.9k points, RADIAL, 2400 px).

## Build
- `npm ci`; `npm run build:wasm` (Emscripten via native/fetch.sh + build.sh, needs Boost headers; COLMAP patches in
  native/patches/ are applied automatically); `npm run build`; `npm test`; demo: `npx vite build --config site/vite.config.ts`.

## What the fork adds
- Lens distortion models, original file names, settings applied at run time, center-crop of slightly different sizes.
- Parallel geometric verification and relative-pose re-estimation in workers (bit-identical results).
- Live preview: global positioning + bundle adjustment every ~1 s (COLMAP patch), onFeatures / onMatchedPair /
  onVerifiedPair callbacks for ViewerStudio's progress views.
- After changes, update ViewerStudio's vendored copy (src/vendor/colmap-wasm, see its README).

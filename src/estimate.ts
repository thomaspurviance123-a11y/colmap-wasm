// Camera estimation in the browser: COLMAP SIFT in Web Workers, SIFT matching
// on the GPU and COLMAP's geometric verification, view-graph calibration and
// global mapper in a worker.

import { exhaustivePairs } from "./pairs.ts";
import type { CalibratedMessage, FeaturesMessage, MapMessage, PreviewMessage, VerifiedMessage, WorkerMessage, WorkerRequest } from "./protocol.ts";
import { SiftMatcher } from "./sift-matcher.ts";
import { CAMERA_MODEL_IDS } from "./types.ts";
import type { CameraModel, Features, ImageInput, PairMatches, Progress, Reconstruction, VerifiedPair } from "./types.ts";

const newWorker = () => new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

const aborted = () => new DOMException("cancelled", "AbortError");

/** One request on a worker; rejects on its errors and on `signal`. */
function request<T extends WorkerMessage>(
  w: Worker,
  req: WorkerRequest,
  log?: (s: string) => void,
  signal?: AbortSignal,
  preview?: (m: PreviewMessage) => void,
): Promise<T> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(aborted());
    const abort = () => reject(aborted());
    signal?.addEventListener("abort", abort, { once: true });
    w.onmessage = (ev: MessageEvent<WorkerMessage>) => {
      const m = ev.data;
      if (m.kind === "log") return log?.(m.text);
      if (m.kind === "preview") return preview?.(m);
      signal?.removeEventListener("abort", abort);
      if (m.kind === "error") reject(new Error(`COLMAP: ${m.text}`));
      else resolve(m as T);
    };
    // A worker the browser stops (often for lack of memory) gets no message.
    w.onerror = (e) => {
      e.preventDefault();
      const where = e.filename ? ` (${e.filename}:${e.lineno})` : "";
      reject(new Error(`COLMAP worker stopped: ${e.message || "no message from the browser; it may have run out of memory"}${where}`));
    };
    w.onmessageerror = () => reject(new Error("COLMAP worker: a message could not be read"));
    w.postMessage(req);
  });
}

const imageName = (im: ImageInput) => (im instanceof File ? im.name : im.name);
const imageData = (im: ImageInput) => (im instanceof File ? im : im.data);

/**
 * Default worker count: one per core but one, at most 6, and fewer on devices
 * with little memory (each SIFT worker holds a few hundred MB on large images).
 */
export function defaultWorkers(): number {
  const memGB = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 8;
  return Math.max(1, Math.min((navigator.hardwareConcurrency || 4) - 1, 6, Math.floor(memGB / 1.5)));
}

export interface ExtractOptions {
  /** Masks aligned with the images (0 = ignore), as COLMAP's `--ImageReader.mask_path`. */
  masks?: (Blob | null | undefined)[];
  /** Parallel workers (default: `defaultWorkers()`). */
  workers?: number;
  onProgress?: (done: number, total: number) => void;
  /** Each image's features as soon as they are found (index in `images`). */
  onFeatures?: (index: number, features: Features) => void;
  signal?: AbortSignal;
}

/** COLMAP SIFT (CPU defaults, as `colmap feature_extractor`) on every image. */
export async function extractFeatures(images: ImageInput[], options: ExtractOptions = {}): Promise<Features[]> {
  const { masks, onProgress, signal } = options;
  const n = Math.max(1, Math.min(images.length, options.workers ?? defaultWorkers()));
  const workers = Array.from({ length: n }, newWorker);
  const results: Features[] = new Array(images.length);
  let next = 0, done = 0;
  try {
    await Promise.all(
      workers.map(async (w) => {
        while (next < images.length) {
          const id = next++;
          const m = await request<FeaturesMessage>(w, { kind: "extract", id, data: imageData(images[id]), mask: masks?.[id] ?? undefined }, undefined, signal);
          const { kind: _k, id: _i, ...features } = m;
          results[id] = features;
          options.onFeatures?.(id, features);
          onProgress?.(++done, images.length);
        }
      }),
    );
  } finally {
    workers.forEach((w) => w.terminate());
  }
  return results;
}

/** Order of the `model` argument of the wasm `cw_map_begin`. */
const WASM_MODELS: CameraModel[] = ["SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV"];

export interface MapOptions {
  /**
   * Shared camera model (default "RADIAL"). Pinhole only suits images that are
   * already undistorted; real camera photos need a distortion model.
   */
  cameraModel?: CameraModel;
  /** Seed for every RANSAC and the mapper (default 0): the same input gives the same cameras. */
  seed?: number;
  /** Parallel workers for the geometric verification (default: `defaultWorkers()`; 1 = in the mapping worker). */
  workers?: number;
  /** Progress of the parallel geometric verification (pairs). */
  onProgress?: (done: number, total: number) => void;
  /**
   * The global mapper's in-progress result, about once per second: step 1
   * while the cameras are placed, 2–4 refinement iterations, 5 final
   * refinement. Points are thinned to ~30k.
   */
  onPreview?: (step: number, preview: Reconstruction) => void;
  /** The last pair of each verification chunk as soon as it is checked (for a live view). */
  onVerifiedPair?: (pair: VerifiedPair) => void;
  /** COLMAP's log lines (verification, calibration and mapper stages). */
  onLog?: (line: string) => void;
  signal?: AbortSignal;
}

function posesToImages(names: string[], poses: Float64Array): Reconstruction["images"] {
  return names.map((name, i) => {
    const p = poses.subarray(13 * i, 13 * i + 13);
    return p[0]
      ? { name, registered: true, R: Float64Array.from(p.subarray(1, 10)), t: [p[10], p[11], p[12]] as [number, number, number] }
      : { name, registered: false, R: null, t: null };
  });
}

/** The last two-view geometry in a verification result (layout: native/entry/web.cc, PutGeometry). */
function lastGeometry(v: VerifiedMessage): { a: number; b: number; inliers: Uint32Array } | null {
  const d = v.d;
  let i = 0, ui = 0;
  let last: { a: number; b: number; inliers: Uint32Array } | null = null;
  while (i < d.length) {
    const a = d[i++], b = d[i++];
    i += 2; // config, tri_angle
    const mask = d[i++];
    if (mask & 1) i += 9;
    if (mask & 2) i += 9;
    if (mask & 4) i += 9;
    if (mask & 8) i += 7;
    for (const bit of [16, 32]) {
      if (mask & bit) {
        i += 4; // model, width, height, prior focal
        i += 1 + d[i]; // n, params
      }
    }
    const count = d[i++];
    last = { a, b, inliers: v.u.subarray(ui, ui + 2 * count) };
    ui += 2 * count;
  }
  return last;
}

/**
 * COLMAP's geometric verification of every pair (or, with the calibrated
 * `camera`, the view-graph calibration's relative-pose re-estimation), spread
 * over workers: each gets a share of the pairs and only the keypoints those
 * pairs use. Same camera and seed as COLMAP's own sequential run, so the
 * result is the same, only faster. Verification returns undefined with one
 * worker (the mapper verifies itself).
 */
async function pairsParallel(
  label: string,
  width: number,
  height: number,
  model: number,
  features: Features[],
  matches: PairMatches[],
  seed: number,
  options: MapOptions,
  camera?: Float64Array,
): Promise<VerifiedMessage[] | undefined> {
  const n = Math.max(1, Math.min(options.workers ?? defaultWorkers(), Math.ceil(matches.length / 50)));
  if (n < 2 && !camera) return undefined;
  // Small chunks keep the workers evenly busy; neighbouring pairs share images.
  const size = Math.max(20, Math.ceil(matches.length / (n * 8)));
  const chunks: PairMatches[][] = [];
  for (let i = 0; i < matches.length; i += size) chunks.push(matches.slice(i, i + size));
  const workers = Array.from({ length: n }, newWorker);
  const results: VerifiedMessage[] = new Array(chunks.length);
  let next = 0, done = 0;
  options.onLog?.(`[colmap] ${label} on ${n} worker${n > 1 ? "s" : ""}`);
  const t0 = performance.now();
  try {
    await Promise.all(
      workers.map(async (w) => {
        while (next < chunks.length) {
          const c = next++;
          const index: number[] = [];
          const local = new Map<number, number>();
          const at = (i: number) => {
            let k = local.get(i);
            if (k === undefined) {
              k = index.length;
              local.set(i, k);
              index.push(i);
            }
            return k;
          };
          const pairs = chunks[c].map((pm) => ({ ...pm, a: at(pm.a), b: at(pm.b) }));
          results[c] = await request<VerifiedMessage>(
            w,
            { kind: "verify", width, height, model, keypoints: index.map((i) => features[i].keypoints), index, matches: pairs, seed, camera },
            undefined,
            options.signal,
          );
          done += chunks[c].length;
          if (!camera) {
            options.onProgress?.(done, matches.length);
            const g = options.onVerifiedPair && lastGeometry(results[c]);
            const raw = g && chunks[c].find((pm) => pm.a === g.a && pm.b === g.b);
            if (g && raw) {
              const n = g.inliers.length / 2, ia = new Uint32Array(n), ib = new Uint32Array(n);
              for (let k = 0; k < n; k++) {
                ia[k] = g.inliers[2 * k];
                ib[k] = g.inliers[2 * k + 1];
              }
              options.onVerifiedPair!({ a: g.a, b: g.b, raw, ia, ib });
            }
          }
        }
      }),
    );
  } finally {
    workers.forEach((w) => w.terminate());
  }
  options.onLog?.(`[colmap] ${label} in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  return results;
}

/**
 * Geometric verification of the raw matches, view-graph calibration and the
 * global mapper (`colmap geometric_verifier` + `view_graph_calibrator` +
 * `global_mapper`). All images share one camera, so they must have the same size.
 */
export async function reconstruct(
  names: string[],
  features: Features[],
  matches: PairMatches[],
  options: MapOptions = {},
): Promise<Reconstruction> {
  const { width, height } = features[0];
  if (features.some((f) => f.width !== width || f.height !== height)) throw new Error("All images must have the same size (one shared camera).");
  const wasmModel = WASM_MODELS.indexOf(options.cameraModel ?? "RADIAL");
  const seed = options.seed ?? 0;
  const geometries = await pairsParallel("geometric verification", width, height, wasmModel, features, matches, seed, options);
  if (!geometries) options.onProgress?.(matches.length, matches.length);
  const preview =
    options.onPreview &&
    ((m: PreviewMessage) => {
      const pts = m.points;
      const points: Reconstruction["points"] = [];
      for (let j = 0; j < pts.length; j += 6) {
        points.push({ xyz: [pts[j], pts[j + 1], pts[j + 2]], color: [pts[j + 3], pts[j + 4], pts[j + 5]], error: 0, track: [] });
      }
      const camera = { model: "SIMPLE_PINHOLE" as const, width, height, focal: 1.2 * Math.max(width, height), cx: width / 2, cy: height / 2, params: [] };
      options.onPreview!(m.stage, { camera, images: posesToImages(names, m.poses), points });
    });
  const w = newWorker();
  let r: MapMessage;
  try {
    const req: WorkerRequest = { kind: "map", width, height, model: wasmModel, names, keypoints: features.map((f) => f.keypoints), matches, seed, geometries };
    if (!geometries) {
      r = await request<MapMessage>(w, req, options.onLog, options.signal, preview);
    } else {
      // Calibration in the mapping worker, its relative-pose re-estimation in
      // parallel workers, then the global mapper on the same database.
      const cal = await request<CalibratedMessage>(w, { ...req, calibrateOnly: true }, options.onLog, options.signal);
      const byPair = new Map(matches.map((pm) => [`${pm.a},${pm.b}`, pm]));
      const pairs: PairMatches[] = [];
      for (let i = 0; i < cal.pairs.length; i += 2) {
        const a = cal.pairs[i], b = cal.pairs[i + 1];
        const pm = byPair.get(`${a},${b}`);
        const swapped = pm ? undefined : byPair.get(`${b},${a}`);
        if (pm) pairs.push(pm);
        else if (swapped) pairs.push({ a, b, ia: swapped.ib, ib: swapped.ia });
        else throw new Error(`COLMAP: no matches for calibrated pair ${a}, ${b}`);
      }
      const relativePoses = (await pairsParallel("relative pose re-estimation", width, height, wasmModel, features, pairs, seed, options, cal.camera))!;
      r = await request<MapMessage>(w, { kind: "mapRun", seed, relativePoses }, options.onLog, options.signal, preview);
    }
  } finally {
    w.terminate();
  }
  const images = posesToImages(names, r.poses);
  const points: Reconstruction["points"] = [];
  for (let j = 0, at = 0; j < r.points.length / 4; j++) {
    const len = r.tracks[at++];
    const track: [number, number][] = [];
    for (let k = 0; k < len; k++, at += 2) track.push([r.tracks[at], r.tracks[at + 1]]);
    const [i0, k0] = track[0];
    const c = features[i0].colors.subarray(3 * k0, 3 * k0 + 3);
    points.push({ xyz: [r.points[4 * j], r.points[4 * j + 1], r.points[4 * j + 2]], color: [c[0], c[1], c[2]], error: r.points[4 * j + 3], track });
  }
  const model = (Object.keys(CAMERA_MODEL_IDS) as CameraModel[]).find((k) => CAMERA_MODEL_IDS[k] === r.cameraModel) ?? "SIMPLE_PINHOLE";
  const params = Array.from(r.camera);
  // OPENCV has fx, fy, cx, cy; the others f, cx, cy.
  const twoFocals = model === "OPENCV";
  const focal = params.length ? (twoFocals ? (params[0] + params[1]) / 2 : params[0]) : 0;
  const [cx, cy] = twoFocals ? [params[2] ?? width / 2, params[3] ?? height / 2] : [params[1] ?? width / 2, params[2] ?? height / 2];
  return { camera: { model, width, height, focal, cx, cy, params }, images, points };
}

export interface EstimateOptions {
  /** Shared camera model (default "RADIAL"), see `MapOptions.cameraModel`. */
  cameraModel?: CameraModel;
  /** See `MapOptions.onPreview`. */
  onPreview?: MapOptions["onPreview"];
  /** See `ExtractOptions.onFeatures`. */
  onFeatures?: ExtractOptions["onFeatures"];
  /** The last pair of each matching batch as soon as it is matched (for a live view). */
  onMatchedPair?: (pair: PairMatches) => void;
  /** See `MapOptions.onVerifiedPair`. */
  onVerifiedPair?: MapOptions["onVerifiedPair"];
  /** Image pairs to match (default: all pairs; see `sequentialPairs` for video frames). */
  pairs?: [number, number][];
  masks?: (Blob | null | undefined)[];
  workers?: number;
  seed?: number;
  onProgress?: (p: Progress) => void;
  onLog?: (line: string) => void;
  signal?: AbortSignal;
}

export interface EstimateResult {
  reconstruction: Reconstruction;
  features: Features[];
  /** Raw matches (before geometric verification). */
  matches: PairMatches[];
  /** Milliseconds per stage. */
  timings: { features: number; matching: number; mapping: number };
}

/** Cameras and sparse points of a set of images, COLMAP-style, in the browser. */
export async function estimatePoses(images: ImageInput[], options: EstimateOptions = {}): Promise<EstimateResult> {
  const { onProgress, signal } = options;
  const names = images.map(imageName);
  const t0 = performance.now();
  const features = await extractFeatures(images, {
    masks: options.masks,
    workers: options.workers,
    signal,
    onFeatures: options.onFeatures,
    onProgress: (done, total) => onProgress?.({ stage: "features", done, total }),
  });
  const t1 = performance.now();
  const pairs = options.pairs ?? exhaustivePairs(images.length);
  const matcher = await SiftMatcher.create();
  let matches: PairMatches[];
  try {
    matches = await matcher.match(
      features.map((f) => f.descriptors),
      pairs,
      { onProgress: (done, total) => onProgress?.({ stage: "matching", done, total }), onPair: options.onMatchedPair },
    );
  } finally {
    matcher.destroy();
  }
  if (signal?.aborted) throw aborted();
  const t2 = performance.now();
  const reconstruction = await reconstruct(names, features, matches, {
    cameraModel: options.cameraModel,
    seed: options.seed,
    workers: options.workers,
    onPreview: options.onPreview,
    onVerifiedPair: options.onVerifiedPair,
    onLog: options.onLog,
    signal,
    onProgress: (done, total) => {
      onProgress?.({ stage: "verification", done, total });
      if (done === total) onProgress?.({ stage: "mapping", done: 0, total: 1 });
    },
  });
  onProgress?.({ stage: "mapping", done: 1, total: 1 });
  return { reconstruction, features, matches, timings: { features: t1 - t0, matching: t2 - t1, mapping: performance.now() - t2 } };
}

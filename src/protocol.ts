// Messages between the main thread and src/worker.ts.

import type { Features, PairMatches } from "./types.ts";

export type WorkerRequest =
  | { kind: "extract"; id: number; data: Blob; mask?: Blob }
  | {
      kind: "map";
      width: number;
      height: number;
      model: number;
      names: string[];
      keypoints: Float32Array[];
      matches: PairMatches[];
      seed: number;
      /** Two-view geometries verified in parallel (`verify`); then the mapper skips its own verification. */
      geometries?: VerifiedMessage[];
      /**
       * Stop after the view-graph calibration and answer `calibrated`; the
       * relative poses are then re-estimated in parallel (`verify` with
       * `camera`) and the worker continues with `mapRun`.
       */
      calibrateOnly?: boolean;
    }
  | {
      kind: "mapRun";
      seed: number;
      /** Re-estimated two-view geometries of the `calibrated` pairs. */
      relativePoses: VerifiedMessage[];
    }
  | {
      kind: "verify";
      width: number;
      height: number;
      model: number;
      /** Keypoints of the images these pairs use; `index` maps them to input indices. */
      keypoints: Float32Array[];
      index: number[];
      /** Pairs with `a`/`b` as positions in `keypoints`. */
      matches: PairMatches[];
      seed: number;
      /** The calibrated camera (`calibrated.camera`): re-estimate relative poses instead of verifying. */
      camera?: Float64Array;
    };

/** The view-graph calibration is done; these pairs need their relative poses re-estimated. */
export interface CalibratedMessage {
  kind: "calibrated";
  /** Input indices a, b per pair. */
  pairs: Uint32Array;
  /** The calibrated camera (see native/entry/web.cc, PutCamera). */
  camera: Float64Array;
}

/** Two-view geometries of some pairs (see native/entry/web.cc for the layout). */
export interface VerifiedMessage {
  kind: "verified";
  d: Float64Array;
  u: Uint32Array;
}

export interface FeaturesMessage extends Features {
  kind: "features";
  id: number;
}

export interface MapMessage {
  kind: "model";
  registered: number;
  /** COLMAP model id of the estimated camera. */
  cameraModel: number;
  /** The camera's parameters in COLMAP order. */
  camera: Float64Array;
  /** Per input image: registered (0/1), R (row-major, world → camera), t. */
  poses: Float64Array;
  /** Per point: x, y, z, mean reprojection error. */
  points: Float64Array;
  /** Per point: track length, then (image, keypoint) pairs. */
  tracks: Int32Array;
}

/** In-progress reconstruction during the global mapper. */
export interface PreviewMessage {
  kind: "preview";
  /** 1 placing cameras, 2–4 refinement iterations, 5 final refinement. */
  stage: number;
  /** Per input image: registered (0/1), R (row-major), t. */
  poses: Float64Array;
  /** Per point: x, y, z, r, g, b (0–255). */
  points: Float32Array;
}

export type WorkerMessage = FeaturesMessage | MapMessage | VerifiedMessage | CalibratedMessage | PreviewMessage | { kind: "log"; text: string } | { kind: "error"; text: string };

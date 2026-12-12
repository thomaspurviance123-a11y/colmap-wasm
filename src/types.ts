/** An input image: a `File` (its name is used) or any `Blob` with a name. */
export type ImageInput = File | { name: string; data: Blob };

/** COLMAP SIFT features of one image. */
export interface Features {
  width: number;
  height: number;
  count: number;
  /** count × 6: x, y (pixels, COLMAP convention: pixel centres at +0.5) and the affine shape a11, a12, a21, a22. */
  keypoints: Float32Array;
  /** count × 128: COLMAP's uint8 SIFT descriptors. */
  descriptors: Uint8Array;
  /** count × 3: RGB at each keypoint. */
  colors: Uint8Array;
}

/** Raw (unverified) matches between images `a` and `b`. */
export interface PairMatches {
  a: number;
  b: number;
  /** Keypoint indices in A and B. */
  ia: Uint32Array;
  ib: Uint32Array;
}

/** Camera models the mapper can estimate (distortion is refined in bundle adjustment). */
export type CameraModel = "SIMPLE_PINHOLE" | "SIMPLE_RADIAL" | "RADIAL" | "OPENCV";

/** COLMAP model ids, as written to cameras.bin. */
export const CAMERA_MODEL_IDS: Record<CameraModel, number> = { SIMPLE_PINHOLE: 0, SIMPLE_RADIAL: 2, RADIAL: 3, OPENCV: 4 };

/** One camera shared by all images. */
export interface Camera {
  model: CameraModel;
  width: number;
  height: number;
  /** Mean focal length in pixels. */
  focal: number;
  cx: number;
  cy: number;
  /** All parameters in COLMAP order (e.g. RADIAL: f, cx, cy, k1, k2). */
  params: number[];
}

export interface ImagePose {
  name: string;
  registered: boolean;
  /** World → camera rotation, row-major (null if not registered). */
  R: Float64Array | null;
  /** World → camera translation (null if not registered). */
  t: [number, number, number] | null;
}

export interface Point3D {
  xyz: [number, number, number];
  color: [number, number, number];
  /** Mean reprojection error (pixels). */
  error: number;
  /** Observations: [image index, keypoint index]. */
  track: [number, number][];
}

export interface Reconstruction {
  camera: Camera;
  images: ImagePose[];
  points: Point3D[];
}

export type Stage = "features" | "matching" | "verification" | "mapping";

export interface Progress {
  stage: Stage;
  done: number;
  total: number;
}

/** A verified pair: the raw matches and the ones the geometric check kept. */
export interface VerifiedPair {
  a: number;
  b: number;
  /** Raw matches (keypoint indices in A and B). */
  raw: PairMatches;
  /** Kept matches: keypoint indices in A and B. */
  ia: Uint32Array;
  ib: Uint32Array;
}

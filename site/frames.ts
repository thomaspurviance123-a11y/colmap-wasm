// Frames for the demo: evenly spaced frames sampled from a video, or images
// scaled to a common size (the pipeline uses one camera for all of them).

export interface Frame {
  name: string;
  data: Blob;
  thumb: string;
}

const pad = (i: number) => String(i).padStart(5, "0");

function canvasFor(w: number, h: number, maxSide: number) {
  const s = Math.min(1, maxSide / Math.max(w, h));
  const W = Math.round(w * s), H = Math.round(h * s);
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  return { canvas, ctx: canvas.getContext("2d")!, W, H };
}

const toJpeg = (canvas: HTMLCanvasElement) =>
  new Promise<Blob>((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("JPEG encoding failed"))), "image/jpeg", 0.92));

function thumbnail(canvas: HTMLCanvasElement) {
  const t = document.createElement("canvas");
  t.width = 96;
  t.height = Math.round((96 * canvas.height) / canvas.width);
  t.getContext("2d")!.drawImage(canvas, 0, 0, t.width, t.height);
  return t.toDataURL("image/jpeg", 0.7);
}

/** `count` frames at evenly spaced times of the video (centres of equal intervals). */
export async function framesFromVideo(file: File, count: number, maxSide: number, progress: (done: number, total: number) => void): Promise<Frame[]> {
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  const url = URL.createObjectURL(file);
  video.src = url;
  try {
    await new Promise<void>((resolve, reject) => {
      video.onloadeddata = () => resolve();
      video.onerror = () => reject(new Error("This browser can't decode the video."));
    });
    const { canvas, ctx, W, H } = canvasFor(video.videoWidth, video.videoHeight, maxSide);
    const frames: Frame[] = [];
    for (let i = 0; i < count; i++) {
      const t = ((i + 0.5) / count) * video.duration;
      await new Promise<void>((resolve) => {
        video.onseeked = () => resolve();
        video.currentTime = t;
      });
      ctx.drawImage(video, 0, 0, W, H);
      frames.push({ name: `${pad(i)}.jpg`, data: await toJpeg(canvas), thumb: thumbnail(canvas) });
      progress(i + 1, count);
    }
    return frames;
  } finally {
    URL.revokeObjectURL(url);
  }
}

/** Width and height from a JPEG or PNG header (null for other formats). */
async function headerSize(file: File): Promise<[number, number] | null> {
  const b = new Uint8Array(await file.slice(0, 256 * 1024).arrayBuffer());
  if (b[0] === 0x89 && b[1] === 0x50) {
    const v = new DataView(b.buffer);
    return [v.getUint32(16), v.getUint32(20)];
  }
  if (b[0] !== 0xff || b[1] !== 0xd8) return null;
  for (let i = 2; i + 9 < b.length; ) {
    if (b[i] !== 0xff) return null;
    const marker = b[i + 1];
    const len = (b[i + 2] << 8) | b[i + 3];
    // SOF0..SOF15 except DHT (C4), JPG (C8) and DAC (CC)
    if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
      return [(b[i + 7] << 8) | b[i + 8], (b[i + 5] << 8) | b[i + 6]];
    }
    i += 2 + len;
  }
  return null;
}

export interface ImageFrames {
  frames: Frame[];
  /** Images whose size differed from the common one and were center-cropped. */
  cropped: string[];
  /** Common size before scaling. */
  size: [number, number];
}

/**
 * Images in name order, scaled to fit `maxSide`, keeping their file names.
 * Images of slightly different sizes (e.g. after undistortion) are
 * center-cropped to the smallest common size, as the pipeline uses one camera.
 */
export async function framesFromImages(files: File[], maxSide: number, progress: (done: number, total: number) => void): Promise<ImageFrames> {
  const sorted = [...files].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  // Common size from the headers (cheap), falling back to decoding.
  const sizes: [number, number][] = [];
  for (const f of sorted) {
    let s = await headerSize(f);
    if (!s) {
      const bmp = await createImageBitmap(f);
      s = [bmp.width, bmp.height];
      bmp.close();
    }
    sizes.push(s);
  }
  const landscape = sizes.filter(([w, h]) => w >= h).length >= sizes.length / 2;
  const wrongWay = sorted.filter((_, i) => sizes[i][0] >= sizes[i][1] !== landscape);
  if (wrongWay.length) {
    throw new Error(`${wrongWay.length} photo(s) are rotated the other way (e.g. ${wrongWay[0].name}); remove them or rotate them first.`);
  }
  const minW = Math.min(...sizes.map((s) => s[0])), minH = Math.min(...sizes.map((s) => s[1]));
  const cropped: string[] = [];
  const frames: Frame[] = [];
  for (const [i, f] of sorted.entries()) {
    const bmp = await createImageBitmap(f);
    const sx = Math.floor((bmp.width - minW) / 2), sy = Math.floor((bmp.height - minH) / 2);
    if (sx || sy) cropped.push(f.name);
    const scaled = Math.max(minW, minH) > maxSide;
    const { canvas, ctx, W, H } = canvasFor(minW, minH, maxSide);
    ctx.drawImage(bmp, sx, sy, minW, minH, 0, 0, W, H);
    bmp.close();
    // JPEGs that fit and need no crop are passed as they are; anything else is re-encoded
    const data = !scaled && !sx && !sy && f.type === "image/jpeg" ? f : await toJpeg(canvas);
    frames.push({ name: f.name, data, thumb: thumbnail(canvas) });
    progress(i + 1, sorted.length);
  }
  return { frames, cropped, size: [minW, minH] };
}

/** Thumbnails of up to `max` evenly spaced images (for the preview strip). */
export async function thumbsFromImages(files: File[], max = 16): Promise<Frame[]> {
  const sorted = [...files].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  const pick = sorted.filter((_, i) => sorted.length <= max || i % Math.ceil(sorted.length / max) === 0).slice(0, max);
  return Promise.all(
    pick.map(async (f) => {
      const bmp = await createImageBitmap(f, { resizeWidth: 96, resizeQuality: "medium" });
      const c = document.createElement("canvas");
      c.width = bmp.width;
      c.height = bmp.height;
      c.getContext("2d")!.drawImage(bmp, 0, 0);
      bmp.close();
      return { name: f.name, data: f, thumb: c.toDataURL("image/jpeg", 0.7) };
    }),
  );
}

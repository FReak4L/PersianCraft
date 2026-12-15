#!/usr/bin/env node
/**
 * Diskless Chrome 158 CDP + FFmpeg Vertical Video Render Runner.
 *
 * Streams deterministic `HeadlessExperimental.beginFrame` frames directly into
 * FFmpeg stdin (`shell: false`, zero PNGs on disk) from a strictly 127.0.0.1-bound
 * ephemeral HTTP server with path-traversal and `file://` protection.
 *
 * Usage:
 *   node renderer/engine/cdp_pipe.mjs --bundle <path> --output <mp4> [--dry-run] [--port 0]
 */

import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const RENDERER_ROOT = path.resolve(__dirname, "..");
const TEMPLATES_DIR = path.resolve(RENDERER_ROOT, "templates");
const ENGINE_DIR = path.resolve(RENDERER_ROOT, "engine");
const SCENES_DIR = path.resolve(RENDERER_ROOT, "scenes");
const FONTS_DIR = path.resolve(RENDERER_ROOT, "fonts");
const DEFAULT_ASSETS_ROOT = path.resolve(RENDERER_ROOT, "..", "assets");
const DEFAULT_STDERR_RING_BYTES = 32 * 1024;
const DEFAULT_CDP_TIMEOUT_MS = 30_000;
const STAGE_READY_TIMEOUT_MS = 5_000;
const DEFAULT_UNIVERSAL_SAFE_AREA = Object.freeze({
  x: 60,
  y: 250,
  width: 840,
  height: 1120,
});

const RUNTIME_PROFILES = Object.freeze({
  "4gb_safe": Object.freeze({ x264Threads: 2, x264RcLookahead: 20, x264Preset: "veryfast" }),
  "6gb_studio": Object.freeze({ x264Threads: 3, x264RcLookahead: 30, x264Preset: "faster" }),
});

/**
 * 3-Tier Progressive Render Pipeline (exact 1:1 logical CSS layout via `deviceScaleFactor`).
 */
export const RENDER_TIERS = Object.freeze({
  draft_360p12: Object.freeze({
    id: "draft_360p12",
    scaleFactor: 1 / 3,
    fps: 12,
    jpegQuality: 78,
    x264Preset: "ultrafast",
  }),
  preview_540p24: Object.freeze({
    id: "preview_540p24",
    scaleFactor: 0.5,
    fps: 24,
    jpegQuality: 86,
    x264Preset: "veryfast",
  }),
  studio_1080p30: Object.freeze({
    id: "studio_1080p30",
    scaleFactor: 1.0,
    fps: 30,
    jpegQuality: 92,
    x264Preset: "faster",
  }),
});

/**
 * Resolve effective output geometry, scale factor, fps, and encoding defaults for an optional `--render-tier`.
 * Keeps logical stage dimensions unchanged so CSS/RTL/safe-zone layout stays 100% 1:1 across tiers.
 *
 * @param {string | null | undefined} rawTier
 * @param {{ width: number, height: number, fps: number, totalDurationMs: number }} validated
 * @param {{ jpegQuality: number, preset: string }} cliDefaults
 */
export function resolveRenderTierConfig(rawTier, validated, cliDefaults) {
  if (!rawTier) {
    return {
      tierId: null,
      deviceScaleFactor: 1,
      outputWidth: validated.width,
      outputHeight: validated.height,
      fps: validated.fps,
      frameCount: Math.max(1, Math.ceil((validated.totalDurationMs / 1000) * validated.fps)),
      jpegQuality: cliDefaults.jpegQuality,
      preset: cliDefaults.preset,
    };
  }
  const key = String(rawTier).trim().toLowerCase();
  const tier = RENDER_TIERS[key];
  if (!tier) {
    throw new Error(
      `Invalid --render-tier '${rawTier}'; allowed: ${Object.keys(RENDER_TIERS).join(", ")}`,
    );
  }
  const roundEven = (n) => Math.max(64, Math.round(n / 2) * 2);
  const outputWidth = roundEven(validated.width * tier.scaleFactor);
  const outputHeight = roundEven(validated.height * tier.scaleFactor);
  const fps = Math.min(validated.fps, tier.fps);
  const frameCount = Math.max(1, Math.ceil((validated.totalDurationMs / 1000) * fps));
  return {
    tierId: tier.id,
    deviceScaleFactor: tier.scaleFactor,
    outputWidth,
    outputHeight,
    fps,
    frameCount,
    jpegQuality: cliDefaults?.explicitJpegQuality ? cliDefaults.jpegQuality : tier.jpegQuality,
    preset: cliDefaults?.explicitPreset ? cliDefaults.preset : tier.x264Preset,
  };
}

const ALLOWED_FRAME_FORMATS = new Set(["jpeg", "png"]);
const FRAME_FORMAT_TO_VCODEC = Object.freeze({
  jpeg: "mjpeg",
  png: "png",
});
const ALLOWED_X264_PRESETS = new Set([
  "ultrafast",
  "superfast",
  "veryfast",
  "faster",
  "fast",
  "medium",
]);
const DEFAULT_JPEG_QUALITY = 92;
const MIN_JPEG_QUALITY = 60;
const MAX_JPEG_QUALITY = 100;
const MAX_PREVIEW_FRAMES = 16;
const MIN_CONTACT_SHEET_DIM = 1;
const MAX_CONTACT_SHEET_DIM = 6;
const MAX_CONTACT_SHEET_TILES = 24;
const CONTACT_SHEET_TILE_WIDTH = 360;
export const MAX_TRANSPARENT_FFMPEG_PIXELS = 16_000_000;
export const MAX_ASSET_BYTES = 25 * 1024 * 1024;
export const MAX_IMAGE_DIM = 4096;
export const MAX_IMAGE_PIXELS = 16_777_216;
export const MAX_TOTAL_DURATION_MS = 1_800_000;
export const MAX_FRAME_COUNT = 108_000;
const GUARDED_IMAGE_EXTS = new Set([".png", ".jpg", ".jpeg", ".webp"]);

/**
 * Pure-Node header sniffer for PNG / JPEG / WebP pixel dimensions (zero external deps).
 * Reads only the leading header bytes so Chrome never allocates a multi-gigabyte bitmap
 * from a small compressed decompression bomb.
 *
 * @param {string} filePath
 * @returns {{ width: number, height: number, format: string } | null}
 */
export function readImageDimensionsSync(filePath) {
  let fd;
  try {
    fd = fs.openSync(filePath, "r");
    const head = Buffer.alloc(65_536);
    const bytesRead = fs.readSync(fd, head, 0, head.length, 0);
    if (bytesRead < 12) return null;

    // 1. PNG: 8-byte signature + IHDR chunk (width @ 16, height @ 20)
    if (
      bytesRead >= 24 &&
      head[0] === 0x89 &&
      head[1] === 0x50 &&
      head[2] === 0x4e &&
      head[3] === 0x47 &&
      head[4] === 0x0d &&
      head[5] === 0x0a &&
      head[6] === 0x1a &&
      head[7] === 0x0a &&
      head.toString("ascii", 12, 16) === "IHDR"
    ) {
      return {
        width: head.readUInt32BE(16),
        height: head.readUInt32BE(20),
        format: "png",
      };
    }

    // 2. WebP: RIFF....WEBP + VP8 / VP8L / VP8X
    if (
      bytesRead >= 30 &&
      head.toString("ascii", 0, 4) === "RIFF" &&
      head.toString("ascii", 8, 12) === "WEBP"
    ) {
      const chunk = head.toString("ascii", 12, 16);
      if (chunk === "VP8X") {
        const w = 1 + (head[24] | (head[25] << 8) | (head[26] << 16));
        const h = 1 + (head[27] | (head[28] << 8) | (head[29] << 16));
        return { width: w, height: h, format: "webp" };
      }
      if (chunk === "VP8 " && head[23] === 0x9d && head[24] === 0x01 && head[25] === 0x2a) {
        const w = head.readUInt16LE(26) & 0x3fff;
        const h = head.readUInt16LE(28) & 0x3fff;
        return { width: w, height: h, format: "webp" };
      }
      if (chunk === "VP8L" && head[20] === 0x2f) {
        const bits = head.readUInt32LE(21);
        const w = (bits & 0x3fff) + 1;
        const h = ((bits >> 14) & 0x3fff) + 1;
        return { width: w, height: h, format: "webp" };
      }
    }

    // 3. JPEG: SOI (0xFFD8) followed by SOF0..SOF15 (excluding DHT=0xC4, JPG=0xC8, DAC=0xCC)
    if (head[0] === 0xff && head[1] === 0xd8) {
      let offset = 2;
      while (offset + 8 < bytesRead) {
        if (head[offset] !== 0xff) {
          offset += 1;
          continue;
        }
        while (offset < bytesRead && head[offset] === 0xff) offset += 1;
        if (offset >= bytesRead) break;
        const marker = head[offset];
        offset += 1;
        if (marker === 0xd9 || marker === 0xda) break; // EOI or SOS
        if (marker >= 0xd0 && marker <= 0xd7) continue; // RSTn
        if (offset + 2 > bytesRead) break;
        const segLen = head.readUInt16BE(offset);
        if (segLen < 2) break;
        const isSof =
          marker >= 0xc0 &&
          marker <= 0xcf &&
          marker !== 0xc4 &&
          marker !== 0xc8 &&
          marker !== 0xcc;
        if (isSof && offset + 7 <= bytesRead) {
          const height = head.readUInt16BE(offset + 3);
          const width = head.readUInt16BE(offset + 5);
          return { width, height, format: "jpeg" };
        }
        offset += segLen;
      }
    }
    return null;
  } catch {
    return null;
  } finally {
    if (fd !== undefined) {
      try {
        fs.closeSync(fd);
      } catch {
        // Ignore close error
      }
    }
  }
}

/**
 * Parse and validate `--preview-frames <ms1,ms2,...>` (1..16 non-negative integers).
 * @param {string} rawSpec
 * @returns {number[]}
 */
export function parsePreviewFramesSpec(rawSpec) {
  if (typeof rawSpec !== "string" || !rawSpec.trim()) {
    throw new Error("Invalid --preview-frames value: expected comma-separated non-negative ms integers");
  }
  const parts = rawSpec.split(",").map((part) => part.trim());
  if (parts.length === 0 || parts.length > MAX_PREVIEW_FRAMES) {
    throw new Error(
      `Invalid --preview-frames count (${parts.length}): must specify between 1 and ${MAX_PREVIEW_FRAMES} timestamps`,
    );
  }
  /** @type {number[]} */
  const timestamps = [];
  for (const token of parts) {
    if (!/^\d+$/.test(token)) {
      throw new Error(
        `Invalid --preview-frames timestamp "${token}": must be a non-negative integer in milliseconds`,
      );
    }
    const ms = Number(token);
    if (!Number.isSafeInteger(ms) || ms < 0) {
      throw new Error(`Invalid --preview-frames timestamp "${token}": out of safe integer bounds`);
    }
    timestamps.push(ms);
  }
  return timestamps;
}

/**
 * Parse and validate `--contact-sheet <cols>x<rows>` (`1..6` x `1..6`, max 24 tiles).
 * @param {string} rawSpec
 * @returns {{ cols: number, rows: number, tileCount: number }}
 */
export function parseContactSheetSpec(rawSpec) {
  if (typeof rawSpec !== "string") {
    throw new Error("Invalid --contact-sheet value: expected <cols>x<rows> (e.g. 3x2)");
  }
  const match = /^(\d+)x(\d+)$/i.exec(rawSpec.trim());
  if (!match) {
    throw new Error(`Invalid --contact-sheet spec "${rawSpec}": expected <cols>x<rows> (e.g. 3x2)`);
  }
  const cols = Number(match[1]);
  const rows = Number(match[2]);
  if (
    !Number.isInteger(cols) ||
    !Number.isInteger(rows) ||
    cols < MIN_CONTACT_SHEET_DIM ||
    cols > MAX_CONTACT_SHEET_DIM ||
    rows < MIN_CONTACT_SHEET_DIM ||
    rows > MAX_CONTACT_SHEET_DIM
  ) {
    throw new Error(
      `Invalid --contact-sheet grid "${rawSpec}": cols and rows must be in ${MIN_CONTACT_SHEET_DIM}..${MAX_CONTACT_SHEET_DIM}`,
    );
  }
  const tileCount = cols * rows;
  if (tileCount > MAX_CONTACT_SHEET_TILES) {
    throw new Error(
      `Invalid --contact-sheet grid "${rawSpec}": total tiles (${tileCount}) exceeds max ${MAX_CONTACT_SHEET_TILES}`,
    );
  }
  return { cols, rows, tileCount };
}

/**
 * Compute contact-sheet capture timestamps (in ms), preferring unique beat midpoints when beats exist.
 * @param {number} totalDurationMs
 * @param {number} tileCount
 * @param {number} [fps=60]
 * @param {Array<object>|null} [beats=null]
 * @returns {number[]}
 */
export function computeContactSheetTimestamps(totalDurationMs, tileCount, fps = 60, beats = null) {
  const safeCount = Math.max(1, Math.trunc(tileCount));
  const safeFps = Math.max(1, Number(fps || 60));
  const frameStepMs = 1000 / safeFps;
  const beatList = Array.isArray(beats) ? beats.filter((b) => b && typeof b === "object") : [];

  let safeTotal;
  if (typeof totalDurationMs === "number" && Number.isFinite(totalDurationMs) && totalDurationMs > 0) {
    safeTotal = totalDurationMs;
  } else {
    let est = 0;
    for (const beat of beatList) {
      const hasS = typeof beat.start_ms === "number" && Number.isFinite(beat.start_ms) && beat.start_ms >= 0;
      const hasE = typeof beat.end_ms === "number" && Number.isFinite(beat.end_ms);
      const rawD = beat.duration_ms;
      if (hasS && hasE && beat.end_ms > beat.start_ms) {
        est = Math.max(est + (beat.end_ms - beat.start_ms), beat.end_ms);
      } else if (typeof rawD === "number" && Number.isFinite(rawD) && rawD > 0) {
        est += rawD;
      }
    }
    safeTotal = est > 0 ? est : 5000;
  }

  // Mirror renderer/scenes/registry.mjs:normalizeBeats for interval inference.
  const rawMidpoints = [];
  let cursorMs = 0;
  for (let idx = 0; idx < beatList.length; idx += 1) {
    const beat = beatList[idx];
    const startMs =
      typeof beat.start_ms === "number" && Number.isFinite(beat.start_ms)
        ? Math.max(0, beat.start_ms)
        : cursorMs;
    const rawDur = beat.duration_ms;
    let endMs;
    if (typeof beat.end_ms === "number" && Number.isFinite(beat.end_ms) && beat.end_ms > startMs) {
      endMs = beat.end_ms;
    } else if (typeof rawDur === "number" && Number.isFinite(rawDur) && rawDur > 0) {
      endMs = startMs + rawDur;
    } else {
      const remaining = Math.max(500, safeTotal - startMs);
      const remainingCount = Math.max(1, beatList.length - idx);
      endMs = startMs + Math.round(remaining / remainingCount);
    }
    cursorMs = endMs;
    rawMidpoints.push(Math.floor(startMs + 0.5 * (endMs - startMs) + 0.5));
  }

  const maxCaptureMs = Math.max(0, safeTotal - frameStepMs);
  const maxCapInt = Math.max(0, Math.trunc(maxCaptureMs));

  const uniqueMids = [];
  const seen = new Set();
  for (const mid of rawMidpoints) {
    const clamped = Math.min(maxCapInt, Math.max(0, Math.trunc(mid)));
    if (!seen.has(clamped)) {
      seen.add(clamped);
      uniqueMids.push(clamped);
    }
  }

  if (uniqueMids.length === 0) {
    if (safeCount === 1) {
      return [Math.floor(maxCaptureMs * 0.5 + 0.5)];
    }
    const stamps = [];
    for (let i = 0; i < safeCount; i += 1) {
      stamps.push(Math.floor((i / (safeCount - 1)) * maxCaptureMs + 0.5));
    }
    return stamps;
  }

  if (uniqueMids.length === safeCount) {
    return uniqueMids;
  }

  if (uniqueMids.length > safeCount) {
    if (safeCount === 1) {
      return [uniqueMids[Math.floor(uniqueMids.length / 2)]];
    }
    const lastIdx = uniqueMids.length - 1;
    const picked = [];
    for (let i = 0; i < safeCount; i += 1) {
      picked.push(uniqueMids[Math.floor((i * lastIdx) / (safeCount - 1) + 0.5)]);
    }
    return picked;
  }

  const chosen = new Set(uniqueMids);
  for (const gridN of [safeCount, safeCount * 2, safeCount * 4]) {
    if (chosen.size >= safeCount) {
      break;
    }
    for (let i = 0; i < gridN; i += 1) {
      const cand = Math.floor((i / Math.max(1, gridN - 1)) * maxCaptureMs + 0.5);
      if (!chosen.has(cand)) {
        chosen.add(cand);
        if (chosen.size >= safeCount) {
          break;
        }
      }
    }
  }
  const out = Array.from(chosen).sort((a, b) => a - b);
  while (out.length < safeCount) {
    out.push(out.length > 0 ? out[out.length - 1] : 0);
    out.sort((a, b) => a - b);
  }
  return out.slice(0, safeCount);
}

/**
 * Build shell=False FFmpeg arguments for stitching piped contact-sheet tiles into a single image.
 * @param {object} params
 * @param {number} params.cols
 * @param {number} params.rows
 * @param {number} [params.sourceWidth=1080]
 * @param {string} [params.frameFormat="jpeg"]
 * @param {string} params.outputPath
 * @returns {string[]}
 */
export function buildContactSheetFfmpegArgs({
  cols,
  rows,
  sourceWidth = 1080,
  frameFormat = "jpeg",
  outputPath,
}) {
  if (!outputPath || typeof outputPath !== "string") {
    throw new Error("outputPath is required for contact sheet");
  }
  const validatedFormat = resolveFrameFormat(frameFormat);
  const vcodec = FRAME_FORMAT_TO_VCODEC[validatedFormat];
  const rawTileW = Math.min(CONTACT_SHEET_TILE_WIDTH, Math.max(64, Number(sourceWidth || 360)));
  const tileWidth = Math.max(64, rawTileW - (rawTileW % 2));
  const vf = `scale=${tileWidth}:-2:flags=lanczos,tile=${cols}x${rows}:padding=8:margin=8:color=0x0f172a`;

  const args = [
    "-y",
    "-max_alloc",
    "67108864",
    "-protocol_whitelist",
    "file,pipe",
    "-f",
    "image2pipe",
    "-vcodec",
    vcodec,
    "-i",
    "pipe:0",
    "-vf",
    vf,
    "-frames:v",
    "1",
  ];

  const ext = path.extname(outputPath).toLowerCase();
  if (ext === ".jpg" || ext === ".jpeg") {
    args.push("-q:v", "3");
  }

  args.push(String(outputPath));
  return args;
}

/**
 * Validate CDP frame screenshot format (`jpeg` or `png`).
 * @param {string} [frameFormat="jpeg"]
 * @returns {"jpeg" | "png"}
 */
export function resolveFrameFormat(frameFormat = "jpeg") {
  if (typeof frameFormat !== "string" || !ALLOWED_FRAME_FORMATS.has(frameFormat)) {
    throw new Error(`Unsupported frameFormat: ${frameFormat}. Must be "jpeg" or "png"`);
  }
  return /** @type {"jpeg" | "png"} */ (frameFormat);
}

/**
 * Validate JPEG quality integer in [60, 100].
 * @param {number | string} [jpegQuality=92]
 * @returns {number}
 */
export function resolveJpegQuality(jpegQuality = DEFAULT_JPEG_QUALITY) {
  if (typeof jpegQuality === "string" && !/^\d+$/.test(jpegQuality.trim())) {
    throw new Error(
      `Invalid jpegQuality: ${jpegQuality}. Must be an integer in ${MIN_JPEG_QUALITY}..${MAX_JPEG_QUALITY}`,
    );
  }
  const q = Number(jpegQuality);
  if (!Number.isInteger(q) || q < MIN_JPEG_QUALITY || q > MAX_JPEG_QUALITY) {
    throw new Error(
      `Invalid jpegQuality: ${jpegQuality}. Must be an integer in ${MIN_JPEG_QUALITY}..${MAX_JPEG_QUALITY}`,
    );
  }
  return q;
}

/**
 * Resolve and validate x264 preset against the safe allowlist.
 * Defaults to `veryfast` for `4gb_safe` and `faster` for `6gb_studio`.
 * @param {string} [profile="6gb_studio"]
 * @param {string | null} [preset=null]
 * @returns {string}
 */
export function resolveX264Preset(profile = "6gb_studio", preset = null) {
  const prof = RUNTIME_PROFILES[profile] || RUNTIME_PROFILES["6gb_studio"];
  const effective = preset === null || preset === undefined ? prof.x264Preset : preset;
  if (typeof effective !== "string" || !ALLOWED_X264_PRESETS.has(effective)) {
    throw new Error(
      `Unsupported x264 preset: ${effective}. Must be one of: ${Array.from(ALLOWED_X264_PRESETS).join(", ")}`,
    );
  }
  return effective;
}

/**
 * Build the `HeadlessExperimental.beginFrame` screenshot specification.
 * @param {string} [frameFormat="jpeg"]
 * @param {number} [jpegQuality=92]
 * @returns {{ format: "jpeg", quality: number, optimizeForSpeed: true } | { format: "png", optimizeForSpeed: true }}
 */
export function buildBeginFrameScreenshotSpec(
  frameFormat = "jpeg",
  jpegQuality = DEFAULT_JPEG_QUALITY,
) {
  const validatedFormat = resolveFrameFormat(frameFormat);
  if (validatedFormat === "jpeg") {
    return {
      format: "jpeg",
      quality: resolveJpegQuality(jpegQuality),
      optimizeForSpeed: true,
    };
  }
  return {
    format: "png",
    optimizeForSpeed: true,
  };
}

const MIME_TYPES = Object.freeze({
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".woff2": "font/woff2",
  ".ttf": "font/ttf",
  ".otf": "font/otf",
});

const ALLOWED_FONT_EXTS = new Set([".woff2", ".ttf", ".otf"]);
const MAX_FONT_BYTES = 10 * 1024 * 1024; // 10 MiB hard cap per font binary
const MAX_WOFF2_SFNT_BYTES = 32 * 1024 * 1024; // 32 MiB decompressed SFNT ceiling

function readWoff2TotalSfntSizeFromFdSync(fd, fileSize) {
  if (!Number.isFinite(fileSize) || fileSize < 48) return null;
  try {
    const hdr = Buffer.alloc(48);
    const n = fs.readSync(fd, hdr, 0, 48, 0);
    if (n < 48) return null;
    if (hdr.toString("ascii", 0, 4) !== "wOF2") return null;
    const declaredLength = hdr.readUInt32BE(8);
    if (declaredLength !== fileSize) return null;
    const totalSfntSize = hdr.readUInt32BE(16);
    if (totalSfntSize <= 0) return null;
    return totalSfntSize;
  } catch {
    return null;
  }
}

/**
 * Create a bounded byte ring buffer for draining child-process stderr without pipe deadlock.
 * @param {number} [maxBytes=32768]
 * @returns {{ push: (chunk: Buffer | string) => void, toString: () => string, byteLength: () => number }}
 */
export function createBoundedRingBuffer(maxBytes = DEFAULT_STDERR_RING_BYTES) {
  const limit = Math.max(256, Number(maxBytes) || DEFAULT_STDERR_RING_BYTES);
  /** @type {Buffer[]} */
  const chunks = [];
  let totalBytes = 0;

  return {
    push(chunk) {
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk), "utf8");
      if (buf.length === 0) {
        return;
      }
      if (buf.length >= limit) {
        chunks.length = 0;
        chunks.push(buf.subarray(buf.length - limit));
        totalBytes = limit;
        return;
      }
      chunks.push(buf);
      totalBytes += buf.length;
      while (totalBytes > limit && chunks.length > 0) {
        const overflow = totalBytes - limit;
        const head = chunks[0];
        if (head.length <= overflow) {
          chunks.shift();
          totalBytes -= head.length;
        } else {
          chunks[0] = head.subarray(overflow);
          totalBytes -= overflow;
        }
      }
    },
    toString() {
      return Buffer.concat(chunks, totalBytes).toString("utf8");
    },
    byteLength() {
      return totalBytes;
    },
  };
}

/**
 * Allocate an available loopback TCP port via an ephemeral bind-and-close server on `127.0.0.1:0`.
 * Prevents port collisions and `65536` overflow when launching Chrome remote debugging.
 * @returns {Promise<number>}
 */
export async function allocateEphemeralPort() {
  const srv = net.createServer();
  return new Promise((resolve, reject) => {
    srv.once("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      const port = typeof addr === "object" && addr ? addr.port : 0;
      srv.close((closeErr) => {
        if (closeErr) {
          reject(closeErr);
        } else if (!Number.isInteger(port) || port < 1 || port > 65535) {
          reject(new Error(`Failed to allocate ephemeral TCP port: ${port}`));
        } else {
          resolve(port);
        }
      });
    });
  });
}

/**
 * Discover a Playwright-cached Chromium executable inside `cacheBaseDir`,
 * preferring the highest Chromium revision number.
 * @param {string} cacheBaseDir
 * @returns {string | null}
 */
function findPlaywrightChromeInDir(cacheBaseDir) {
  if (!cacheBaseDir || !fs.existsSync(cacheBaseDir)) {
    return null;
  }
  let entries;
  try {
    entries = fs.readdirSync(cacheBaseDir, { withFileTypes: true });
  } catch {
    return null;
  }
  const chromiumDirs = entries
    .filter((d) => d.isDirectory() && /^chromium(?:-\d+)?$/.test(d.name))
    .map((d) => {
      const m = /^chromium-(\d+)$/.exec(d.name);
      return { name: d.name, rev: m ? Number(m[1]) : 0 };
    })
    .sort((a, b) => b.rev - a.rev);

  for (const dirInfo of chromiumDirs) {
    const revDir = path.join(cacheBaseDir, dirInfo.name);
    const preferredSubdirs = ["chrome-linux64", "chrome-linux"];
    for (const sub of preferredSubdirs) {
      const candidate = path.join(revDir, sub, "chrome");
      if (fs.existsSync(candidate)) {
        return candidate;
      }
    }
    try {
      const subEntries = fs.readdirSync(revDir, { withFileTypes: true });
      for (const sub of subEntries) {
        if (sub.isDirectory() && sub.name.startsWith("chrome-linux")) {
          const candidate = path.join(revDir, sub.name, "chrome");
          if (fs.existsSync(candidate)) {
            return candidate;
          }
        }
      }
    } catch {
      // Ignore unreadable cache subdir
    }
  }
  return null;
}

/**
 * Resolve Chrome executable path from `PERSIANCRAFT_CHROME_BIN` / `CHROME_BIN`,
 * standard Linux system paths, or Playwright cache directories.
 * @returns {string}
 */
export function resolveChromeExecutable() {
  if (process.env.PERSIANCRAFT_CHROME_BIN && process.env.PERSIANCRAFT_CHROME_BIN.trim()) {
    return process.env.PERSIANCRAFT_CHROME_BIN.trim();
  }
  if (process.env.CHROME_PATH && process.env.CHROME_PATH.trim()) {
    return process.env.CHROME_PATH.trim();
  }
  if (process.env.CHROME_BIN && process.env.CHROME_BIN.trim()) {
    return process.env.CHROME_BIN.trim();
  }
  const systemCandidates = [
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ];
  for (const bin of systemCandidates) {
    if (fs.existsSync(bin)) {
      return bin;
    }
  }
  const playwrightBases = [];
  const homeDir = os.homedir();
  if (homeDir) {
    playwrightBases.push(path.join(homeDir, ".cache", "ms-playwright"));
  }
  if (!playwrightBases.includes("/root/.cache/ms-playwright")) {
    playwrightBases.push("/root/.cache/ms-playwright");
  }
  for (const base of playwrightBases) {
    const found = findPlaywrightChromeInDir(base);
    if (found) {
      return found;
    }
  }
  return "google-chrome";
}

/**
 * Backward-compatible alias for `resolveChromeExecutable`.
 * @returns {string}
 */
export function resolveChromeBinary() {
  return resolveChromeExecutable();
}

/**
 * Validate a relative path segment against traversal (`..`), `file://`, and null bytes.
 * @param {string} rawPath
 * @returns {boolean}
 */
export function isUnsafePathString(rawPath) {
  if (typeof rawPath !== "string") {
    return true;
  }
  const lower = rawPath.toLowerCase();
  if (rawPath.includes("\0") || rawPath.includes("\\")) {
    return true;
  }
  if (lower.includes("file://") || lower.startsWith("file:")) {
    return true;
  }
  const segments = rawPath.split("/");
  return segments.some((seg) => seg === "..");
}

/**
 * Safely resolve a request path strictly inside `allowedRootDir`.
 * Returns `null` if traversal, null bytes, or escape outside `allowedRootDir` is detected.
 *
 * @param {string} allowedRootDir
 * @param {string} relativeRequestPath
 * @returns {string | null}
 */
export function resolveSafeSubpath(allowedRootDir, relativeRequestPath) {
  if (isUnsafePathString(relativeRequestPath)) {
    return null;
  }
  let decoded;
  try {
    decoded = decodeURIComponent(relativeRequestPath);
  } catch {
    return null;
  }
  if (isUnsafePathString(decoded)) {
    return null;
  }
  const cleaned = decoded.replace(/^\/+/, "");
  const rootAbs = path.resolve(allowedRootDir);
  const candidate = path.resolve(rootAbs, cleaned);
  if (candidate !== rootAbs && !candidate.startsWith(rootAbs + path.sep)) {
    return null;
  }
  // Reject symlinks and verify canonical realpath containment (never fail open on ELOOP or symlinked parent dirs)
  let realRoot;
  try {
    realRoot = fs.realpathSync(rootAbs);
  } catch {
    return null;
  }
  try {
    const lstat = fs.lstatSync(candidate);
    if (lstat.isSymbolicLink()) {
      return null;
    }
    const realTarget = fs.realpathSync(candidate);
    if (realTarget !== realRoot && !realTarget.startsWith(realRoot + path.sep)) {
      return null;
    }
    return realTarget;
  } catch (err) {
    if (!err || err.code !== "ENOENT") {
      return null;
    }
    const pendingSegments = [];
    let probe = candidate;
    while (probe !== rootAbs) {
      try {
        const ancStat = fs.lstatSync(probe);
        if (ancStat.isSymbolicLink()) {
          return null;
        }
        const realAnc = fs.realpathSync(probe);
        if (realAnc !== realRoot && !realAnc.startsWith(realRoot + path.sep)) {
          return null;
        }
        return path.join(realAnc, ...pendingSegments.reverse());
      } catch (ancErr) {
        if (!ancErr || ancErr.code !== "ENOENT") {
          return null;
        }
        pendingSegments.push(path.basename(probe));
        const parent = path.dirname(probe);
        if (parent === probe) {
          return null;
        }
        probe = parent;
      }
    }
    return path.join(realRoot, ...pendingSegments.reverse());
  }
}

/**
 * Check whether `targetPath` is strictly contained within `allowedRootDir`.
 * Also checks canonical realpaths when both paths exist on disk to prevent symlink escapes.
 *
 * @param {string} allowedRootDir
 * @param {string} rawTargetPath
 * @returns {string | null}
 */
function resolveAssetWithinRoot(allowedRootDir, rawTargetPath) {
  if (typeof rawTargetPath !== "string" || !rawTargetPath.trim() || isUnsafePathString(rawTargetPath)) {
    return null;
  }
  const rootAbs = path.resolve(allowedRootDir);
  const resolved = path.isAbsolute(rawTargetPath)
    ? path.resolve(rawTargetPath)
    : path.resolve(rootAbs, rawTargetPath);

  if (!resolved.startsWith(rootAbs + path.sep)) {
    return null;
  }

  try {
    if (fs.existsSync(rootAbs) && fs.existsSync(resolved)) {
      const realRoot = fs.realpathSync(rootAbs);
      const realTarget = fs.realpathSync(resolved);
      if (!realTarget.startsWith(realRoot + path.sep)) {
        return null;
      }
      return realTarget;
    }
  } catch {
    return null;
  }

  return resolved;
}

/**
 * Normalize a raw render bundle (supporting both `composition_graph` and flat `canvas` shapes).
 * @param {Record<string, any>} rawBundle
 * @returns {Record<string, any>}
 */
function extractNormalizedGraph(rawBundle) {
  if (rawBundle.composition_graph && typeof rawBundle.composition_graph === "object") {
    return rawBundle.composition_graph;
  }
  if (rawBundle.graph && typeof rawBundle.graph === "object") {
    return rawBundle.graph;
  }
  if (rawBundle.canvas && typeof rawBundle.canvas === "object") {
    const canvas = rawBundle.canvas;
    const layers = Array.isArray(rawBundle.layers)
      ? rawBundle.layers
      : Array.isArray(rawBundle.overlay_descriptors)
        ? rawBundle.overlay_descriptors
        : [];
    return {
      width: canvas.width ?? 1080,
      height: canvas.height ?? 1920,
      fps: canvas.fps ?? 60,
      total_duration_ms: canvas.total_duration_ms ?? rawBundle.total_duration_ms ?? 0,
      safe_zone_profile: canvas.safe_zone_profile ?? "universal",
      safe_area: canvas.safe_area ?? { ...DEFAULT_UNIVERSAL_SAFE_AREA },
      layers,
    };
  }
  return rawBundle;
}

/**
 * Validate and normalize a PersianCraft render bundle JSON object.
 * Throws descriptive errors on invalid structure or forbidden asset paths.
 *
 * @param {unknown} rawBundle
 * @param {object} [options]
 * @param {string} [options.assetsRoot]
 * @returns {{
 *   graph: object,
 *   timeline: object | null,
 *   width: number,
 *   height: number,
 *   fps: number,
 *   totalDurationMs: number,
 *   frameCount: number,
 *   audioPath: string | null,
 *   assetAllowlist: Map<string, string>,
 *   bundle: object
 * }}
 */
export function validateBundle(rawBundle, { assetsRoot } = {}) {
  if (!rawBundle || typeof rawBundle !== "object" || Array.isArray(rawBundle)) {
    throw new Error("Bundle JSON must be an object");
  }

  const graph = extractNormalizedGraph(rawBundle);
  if (!graph || typeof graph !== "object") {
    throw new Error("Bundle is missing composition_graph");
  }

  const width = Number(graph.width ?? 1080);
  const height = Number(graph.height ?? 1920);
  const fps = Number(graph.fps ?? 60);
  const totalDurationMs = Number(graph.total_duration_ms ?? 0);

  if (!Number.isInteger(width) || width < 64 || width > 4096) {
    throw new Error(`Invalid canvas width: ${width}`);
  }
  if (!Number.isInteger(height) || height < 64 || height > 4096) {
    throw new Error(`Invalid canvas height: ${height}`);
  }
  if (!Number.isInteger(fps) || fps < 1 || fps > 120) {
    throw new Error(`Invalid fps: ${fps}`);
  }
  if (!Number.isFinite(totalDurationMs) || totalDurationMs <= 0 || totalDurationMs > MAX_TOTAL_DURATION_MS) {
    throw new Error(`Invalid total_duration_ms: ${totalDurationMs}`);
  }

  const layers = Array.isArray(graph.layers) ? graph.layers : [];
  for (const layer of layers) {
    if (layer && typeof layer.asset_ref === "string" && layer.asset_ref.trim()) {
      if (isUnsafePathString(layer.asset_ref)) {
        throw new Error(`Blocked unsafe layer asset_ref: ${layer.asset_ref}`);
      }
    }
  }

  const allowedAssetsRoot = path.resolve(
    assetsRoot || process.env.PERSIANCRAFT_ASSETS_ROOT || DEFAULT_ASSETS_ROOT,
  );
  const assetAllowlist = new Map();
  const rawAssets = rawBundle.assets;
  if (rawAssets && typeof rawAssets === "object" && !Array.isArray(rawAssets)) {
    for (const [key, diskPath] of Object.entries(rawAssets)) {
      let decodedKey;
      try {
        decodedKey = decodeURIComponent(key);
      } catch {
        throw new Error(`Blocked unsafe bundle asset key: ${key}`);
      }
      if (isUnsafePathString(key) || isUnsafePathString(decodedKey) || typeof diskPath !== "string") {
        throw new Error(`Blocked unsafe bundle asset entry: ${key}`);
      }
      const safeDiskPath = resolveAssetWithinRoot(allowedAssetsRoot, diskPath);
      if (!safeDiskPath) {
        throw new Error(
          `Blocked unsafe bundle asset path outside assetsRoot (${allowedAssetsRoot}): ${key}`,
        );
      }
      const normalizedKey = decodedKey.replace(/^\/+/, "");
      assetAllowlist.set(normalizedKey, safeDiskPath);
    }
  }

  const hasExplicitNullAudio =
    Object.prototype.hasOwnProperty.call(rawBundle, "audio_path") && rawBundle.audio_path === null;
  const rawAudio = hasExplicitNullAudio
    ? null
    : rawBundle.audio_path !== undefined
      ? rawBundle.audio_path
      : (rawBundle.output_paths?.audio_master ?? null);
  let audioPath = null;
  if (rawAudio !== null && rawAudio !== undefined && String(rawAudio).trim() !== "") {
    const audioStr = String(rawAudio).trim();
    if (isUnsafePathString(audioStr)) {
      throw new Error(`Blocked unsafe audio_path: ${audioStr}`);
    }
    audioPath = audioStr;
  }

  const frameCount = Math.max(1, Math.ceil((totalDurationMs / 1000) * fps));
  if (frameCount > MAX_FRAME_COUNT) {
    throw new Error(`Bundle frameCount (${frameCount}) exceeds safety cap (${MAX_FRAME_COUNT})`);
  }
  const normalizedBundle = {
    ...rawBundle,
    composition_graph: graph,
    word_timeline: rawBundle.word_timeline || rawBundle.timeline || null,
  };

  return {
    graph,
    timeline: normalizedBundle.word_timeline,
    width,
    height,
    fps,
    totalDurationMs,
    frameCount,
    audioPath,
    assetAllowlist,
    bundle: normalizedBundle,
  };
}

/**
 * Build hardened Chrome 158 headless launch flags pinned strictly to `127.0.0.1:<renderPort>`.
 *
 * @param {number} renderPort
 * @param {object} [options]
 * @param {number} [options.width=1080]
 * @param {number} [options.height=1920]
 * @param {number | null} [options.remoteDebuggingPort=null]
 * @param {string | null} [options.userDataDir=null]
 * @param {boolean} [options.noSandbox]
 * @returns {string[]}
 */
export function buildChromeFlags(
  renderPort,
  {
    width = 1080,
    height = 1920,
    remoteDebuggingPort = null,
    userDataDir = null,
    noSandbox = process.env.PERSIANCRAFT_CHROME_NO_SANDBOX === "1",
  } = {},
) {
  const port = Number(renderPort);
  if (!Number.isInteger(port) || port < 0 || port > 65535) {
    throw new RangeError(`Invalid renderPort: ${renderPort}`);
  }

  const flags = [
    "--headless=new",
    "--enable-begin-frame-control",
    "--disable-dev-shm-usage",
    "--renderer-process-limit=1",
    "--disable-gpu",
    "--disable-background-networking",
    "--disable-extensions",
    "--mute-audio",
    "--hide-scrollbars",
    "--no-first-run",
    "--no-default-browser-check",
    "--proxy-server=http://127.0.0.1:0",
    `--proxy-bypass-list=127.0.0.1:${port}`,
    `--window-size=${width},${height}`,
  ];

  if (noSandbox) {
    flags.push("--no-sandbox");
  }

  if (userDataDir && typeof userDataDir === "string") {
    flags.push(`--user-data-dir=${userDataDir}`);
  }

  if (remoteDebuggingPort !== null && remoteDebuggingPort !== undefined) {
    flags.push(`--remote-debugging-port=${Number(remoteDebuggingPort)}`);
  }

  return flags;
}

/**
 * Build shell=False FFmpeg argument array for diskless stdin frame piping.
 * Enforces closed 0.5s GOP, BT.709 colorimetry, 48 kHz AAC with `aresample=async=1:first_pts=0`,
 * and STRICTLY omits `-use_editlist 0` per ADR-004.
 *
 * @param {object} params
 * @param {number} [params.width=1080]
 * @param {number} [params.height=1920]
 * @param {number} [params.fps=60]
 * @param {string | null} [params.audioPath=null]
 * @param {string} params.outputPath
 * @param {string} [params.profile="6gb_studio"]
 * @returns {string[]}
 */
const AUDIO_DEMUXER_BY_EXT = Object.freeze({
  ".wav": "wav",
  ".mp3": "mp3",
  ".ogg": "ogg",
  ".opus": "ogg",
  ".aac": "aac",
  ".flac": "flac",
  ".m4a": "mov,mp4,m4a,3gp,3g2,mj2",
  ".mp4": "mov,mp4,m4a,3gp,3g2,mj2",
  ".webm": "matroska,webm",
  ".mkv": "matroska,webm",
});

/**
 * Infer explicit FFmpeg audio demuxer from file extension.
 * @param {string} audioPath
 * @returns {string | null}
 */
export function inferAudioDemuxer(audioPath) {
  const ext = path.extname(String(audioPath || "")).toLowerCase();
  return AUDIO_DEMUXER_BY_EXT[ext] || null;
}

export function buildFfmpegArgs({
  width = 1080,
  height = 1920,
  fps = 60,
  audioPath = null,
  outputPath,
  profile = "6gb_studio",
  audioCopyVerified = false,
  frameFormat = "jpeg",
  preset = null,
  sourceWidth = null,
  sourceHeight = null,
  noAudio = false,
}) {
  if (!outputPath || typeof outputPath !== "string") {
    throw new Error("outputPath is required");
  }
  const validatedFormat = resolveFrameFormat(frameFormat);
  const vcodec = FRAME_FORMAT_TO_VCODEC[validatedFormat];
  const effectivePreset = resolveX264Preset(profile, preset);
  const prof = RUNTIME_PROFILES[profile] || RUNTIME_PROFILES["6gb_studio"];
  const keyint = fps === 60 ? 30 : fps === 30 ? 15 : Math.max(1, Math.floor(fps / 2));
  const x264Params = [
    `threads=${prof.x264Threads}`,
    "lookahead_threads=1",
    `rc-lookahead=${prof.x264RcLookahead}`,
    `keyint=${keyint}`,
    `min-keyint=${keyint}`,
    "scenecut=0",
    "ref=3",
    "bframes=2",
    "open-gop=0",
  ].join(":");

  const effSrcW = sourceWidth ?? width;
  const effSrcH = sourceHeight ?? height;
  const needsResize = effSrcW !== width || effSrcH !== height;
  const silentMode = Boolean(noAudio);
  const sarPrefix = silentMode ? "setsar=1," : "";
  const vfFilter = needsResize
    ? `scale=${width}:${height}:flags=lanczos:out_color_matrix=bt709:out_range=tv,${sarPrefix}format=yuv420p,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709`
    : `scale=out_color_matrix=bt709:out_range=tv,${sarPrefix}format=yuv420p,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709`;

  const args = [
    "-y",
    "-max_alloc",
    "67108864",
    "-protocol_whitelist",
    "file,pipe",
    "-f",
    "image2pipe",
    "-vcodec",
    vcodec,
    "-framerate",
    String(fps),
    "-i",
    "pipe:0",
  ];

  if (!silentMode) {
    if (audioPath) {
      args.push("-protocol_whitelist", "file,pipe");
      const demuxer = inferAudioDemuxer(audioPath);
      if (demuxer) {
        args.push("-f", demuxer);
      }
      args.push("-i", String(audioPath));
    } else {
      args.push("-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000");
    }
  }

  const audioExt = audioPath ? path.extname(String(audioPath)).toLowerCase() : "";
  const copyAudio = Boolean(audioCopyVerified) && (audioExt === ".m4a" || audioExt === ".aac");

  args.push(
    "-vf",
    vfFilter,
    "-c:v",
    "libx264",
    "-profile:v",
    "high",
    "-preset",
    effectivePreset,
    "-crf",
    "20",
    "-pix_fmt",
    "yuv420p",
    "-colorspace",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
    "-color_range",
    "tv",
    "-x264-params",
    x264Params,
    "-maxrate",
    "8M",
    "-bufsize",
    "8M",
  );

  if (silentMode) {
    args.push("-an", "-video_track_timescale", "90000", "-movflags", "+faststart", String(outputPath));
    return args;
  }

  if (copyAudio) {
    args.push("-c:a", "copy");
  } else {
    args.push(
      "-c:a",
      "aac",
      "-b:a",
      "192k",
      "-ar",
      "48000",
      "-ac",
      "2",
      "-af",
      audioPath ? "aresample=async=1:first_pts=0,apad" : "aresample=async=1:first_pts=0",
    );
  }

  args.push("-movflags", "+faststart", "-shortest", String(outputPath));

  return args;
}

/**
 * Start a strictly `127.0.0.1`-bound ephemeral HTTP server serving ONLY:
 * - `/templates/*` (from `renderer/templates/`)
 * - `/engine/*` (from `renderer/engine/`)
 * - `/scenes/*` (from `renderer/scenes/`, immutable cache)
 * - `/assets/*` (strictly whitelisted bundle asset paths, immutable cache)
 *
 * @param {Map<string, string>} [assetAllowlist=new Map()]
 * @param {number} [listenPort=0]
 * @returns {Promise<{ server: http.Server, port: number, close: () => Promise<void> }>}
 */
export async function createStageServer(assetAllowlist = new Map(), listenPort = 0) {
  const server = http.createServer((req, res) => {
    const rawUrl = req.url || "/";
    if (req.method !== "GET" && req.method !== "HEAD") {
      res.writeHead(405, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Method Not Allowed");
      return;
    }

    const pathname = rawUrl.split("?")[0];
    if (isUnsafePathString(pathname)) {
      res.writeHead(403, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Forbidden");
      return;
    }

    let filePath = null;
    let isImmutableRoute = false;
    if (pathname === "/" || pathname === "/stage.html") {
      filePath = path.join(TEMPLATES_DIR, "stage.html");
    } else if (pathname.startsWith("/templates/")) {
      filePath = resolveSafeSubpath(TEMPLATES_DIR, pathname.slice("/templates/".length));
    } else if (pathname.startsWith("/engine/")) {
      filePath = resolveSafeSubpath(ENGINE_DIR, pathname.slice("/engine/".length));
    } else if (pathname.startsWith("/scenes/")) {
      filePath = resolveSafeSubpath(SCENES_DIR, pathname.slice("/scenes/".length));
      isImmutableRoute = true;
    } else if (pathname.startsWith("/fonts/")) {
      filePath = resolveSafeSubpath(FONTS_DIR, pathname.slice("/fonts/".length));
      isImmutableRoute = true;
    } else if (pathname.startsWith("/assets/")) {
      const rawKey = pathname.slice("/assets/".length);
      let decodedKey;
      try {
        decodedKey = decodeURIComponent(rawKey);
      } catch {
        res.writeHead(400, { "Content-Type": "text/plain; charset=utf-8" });
        res.end("Bad Request");
        return;
      }
      if (isUnsafePathString(rawKey) || isUnsafePathString(decodedKey)) {
        res.writeHead(403, { "Content-Type": "text/plain; charset=utf-8" });
        res.end("Forbidden");
        return;
      }
      const normalizedKey = decodedKey.replace(/^\/+/, "");
      if (assetAllowlist.has(normalizedKey)) {
        filePath = assetAllowlist.get(normalizedKey);
        isImmutableRoute = true;
      }
    }

    let fd = -1;
    let stat = null;
    const closeFd = () => {
      if (fd >= 0) {
        try {
          fs.closeSync(fd);
        } catch {
          // Ignore close error
        }
        fd = -1;
      }
    };
    if (filePath) {
      try {
        const openFlags = fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW || 0);
        fd = fs.openSync(filePath, openFlags);
        stat = fs.fstatSync(fd);
      } catch {
        closeFd();
        stat = null;
      }
    }
    if (!filePath || fd < 0 || !stat || !stat.isFile()) {
      closeFd();
      res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Not Found");
      return;
    }

    const ext = path.extname(filePath).toLowerCase();
    if (pathname.startsWith("/fonts/")) {
      if (!ALLOWED_FONT_EXTS.has(ext)) {
        closeFd();
        res.writeHead(403, { "Content-Type": "text/plain; charset=utf-8" });
        res.end("Forbidden font file type");
        return;
      }
      if (stat.size > MAX_FONT_BYTES) {
        closeFd();
        res.writeHead(413, { "Content-Type": "text/plain; charset=utf-8" });
        res.end("Font binary exceeds 10 MiB byte limit");
        return;
      }
      if (ext === ".woff2") {
        const sfntSize = readWoff2TotalSfntSizeFromFdSync(fd, stat.size);
        if (sfntSize === null || sfntSize > MAX_WOFF2_SFNT_BYTES) {
          closeFd();
          res.writeHead(413, { "Content-Type": "text/plain; charset=utf-8" });
          res.end("Invalid or oversized WOFF2 SFNT header");
          return;
        }
      }
    }
    if (pathname.startsWith("/assets/")) {
      if (stat.size > MAX_ASSET_BYTES) {
        closeFd();
        res.writeHead(413, { "Content-Type": "text/plain; charset=utf-8" });
        res.end("Asset exceeds 25 MiB byte limit");
        return;
      }
      if (GUARDED_IMAGE_EXTS.has(ext)) {
        const dims = readImageDimensionsSync(filePath);
        if (
          dims &&
          (dims.width > MAX_IMAGE_DIM ||
            dims.height > MAX_IMAGE_DIM ||
            dims.width * dims.height > MAX_IMAGE_PIXELS)
        ) {
          closeFd();
          res.writeHead(413, { "Content-Type": "text/plain; charset=utf-8" });
          res.end(
            `Image asset dimensions ${dims.width}x${dims.height} exceed ${MAX_IMAGE_DIM}x${MAX_IMAGE_DIM} safety cap`,
          );
          return;
        }
      }
    }
    const contentType = MIME_TYPES[ext] || "application/octet-stream";
    const cacheControl = isImmutableRoute ? "public, max-age=3600, immutable" : "no-store";
    res.writeHead(200, {
      "Content-Type": contentType,
      "Cache-Control": cacheControl,
      "X-Content-Type-Options": "nosniff",
      "Content-Security-Policy": "default-src 'self' 'unsafe-inline' data:; connect-src 'self';",
    });

    if (req.method === "HEAD") {
      closeFd();
      res.end();
      return;
    }

    const streamFd = fd;
    fd = -1;
    const stream = fs.createReadStream(null, { fd: streamFd, start: 0, autoClose: true });
    stream.on("error", () => {
      if (!res.headersSent) {
        res.writeHead(500);
      }
      res.end();
    });
    stream.pipe(res);
  });

  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(listenPort, "127.0.0.1", () => {
      server.off("error", reject);
      resolve();
    });
  });

  const addr = server.address();
  const port = typeof addr === "object" && addr ? addr.port : listenPort;

  return {
    server,
    port,
    close: () =>
      new Promise((resolve) => {
        if (typeof server.closeAllConnections === "function") {
          server.closeAllConnections();
        }
        server.close(() => resolve());
      }),
  };
}

/**
 * Minimal pure Node 22 WebSocket client for Chrome DevTools Protocol (CDP).
 * Uses a null-prototype dictionary for pending commands, rejects all pending
 * commands on close/error, and enforces a per-command timeout.
 */
class RawCdpClient {
  /**
   * @param {string} wsUrl
   * @param {number} [commandTimeoutMs=30000]
   */
  constructor(wsUrl, commandTimeoutMs = DEFAULT_CDP_TIMEOUT_MS) {
    this.wsUrl = wsUrl;
    this.commandTimeoutMs = commandTimeoutMs;
    this.ws = null;
    this.nextId = 1;
    /** @type {Record<string, { resolve: (val: any) => void, reject: (err: Error) => void, cancelTimeout: () => void }>} */
    this.pendingObj = Object.create(null);
  }

  /**
   * Reject every in-flight CDP command and cancel all command timers.
   * @param {Error} err
   */
  rejectAllPending(err) {
    for (const key of Object.keys(this.pendingObj)) {
      const entry = this.pendingObj[key];
      Reflect.deleteProperty(this.pendingObj, key);
      entry.cancelTimeout();
      entry.reject(err);
    }
  }

  async connect() {
    this.ws = new WebSocket(this.wsUrl);
    await new Promise((resolve, reject) => {
      const onOpen = () => {
        this.ws.removeEventListener("error", onError);
        resolve();
      };
      const onError = (err) => {
        this.ws.removeEventListener("open", onOpen);
        reject(new Error(`CDP WebSocket connection failed: ${err?.message || "unknown error"}`));
      };
      this.ws.addEventListener("open", onOpen, { once: true });
      this.ws.addEventListener("error", onError, { once: true });
    });

    this.ws.addEventListener("message", (event) => {
      let msg;
      try {
        msg = JSON.parse(String(event.data));
      } catch {
        return;
      }
      if (msg.id !== undefined && msg.id !== null) {
        const key = String(msg.id);
        const entry = this.pendingObj[key];
        if (entry) {
          Reflect.deleteProperty(this.pendingObj, key);
          entry.cancelTimeout();
          if (msg.error) {
            entry.reject(new Error(`CDP error (${msg.error.code}): ${msg.error.message}`));
          } else {
            entry.resolve(msg.result);
          }
        }
      }
    });

    this.ws.addEventListener("error", (err) => {
      this.rejectAllPending(
        new Error(`CDP WebSocket transport error: ${err?.message || "socket failure"}`),
      );
    });

    this.ws.addEventListener("close", (event) => {
      this.rejectAllPending(
        new Error(`CDP WebSocket closed unexpectedly (code ${event?.code ?? "unknown"})`),
      );
    });
  }

  /**
   * @param {string} method
   * @param {object} [params={}]
   * @param {number} [timeoutMs]
   * @returns {Promise<any>}
   */
  send(method, params = {}, timeoutMs = this.commandTimeoutMs) {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return Promise.reject(new Error("CDP WebSocket is not open"));
    }
    const id = this.nextId++;
    const key = String(id);
    return new Promise((resolve, reject) => {
      const ac = new AbortController();
      const cancelTimeout = () => ac.abort();

      delay(timeoutMs, undefined, { signal: ac.signal })
        .then(() => {
          if (this.pendingObj[key]) {
            Reflect.deleteProperty(this.pendingObj, key);
            reject(new Error(`CDP command timed out after ${timeoutMs}ms: ${method}`));
          }
        })
        .catch(() => {
          // Aborted cleanly when response arrived or socket closed
        });

      this.pendingObj[key] = { resolve, reject, cancelTimeout };
      try {
        this.ws.send(JSON.stringify({ id, method, params }));
      } catch (sendErr) {
        Reflect.deleteProperty(this.pendingObj, key);
        cancelTimeout();
        reject(sendErr instanceof Error ? sendErr : new Error(String(sendErr)));
      }
    });
  }

  close() {
    this.rejectAllPending(new Error("CDP client closed"));
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        // Ignore teardown errors
      }
    }
  }
}

/**
 * Execute a stage JS expression via CDP `Runtime.evaluate` and throw on any JS exceptionDetails.
 * @param {RawCdpClient} cdp
 * @param {string} expression
 * @param {string} label
 * @returns {Promise<any>}
 */
async function runStageExpression(cdp, expression, label, options = {}) {
  const res = await cdp.send("Runtime.evaluate", {
    expression,
    returnByValue: true,
    awaitPromise: Boolean(options?.awaitPromise),
  });
  if (res?.exceptionDetails) {
    const detail =
      res.exceptionDetails.exception?.description ||
      res.exceptionDetails.text ||
      "Unhandled stage JavaScript exception";
    throw new Error(`Stage JS exception during ${label}: ${detail}`);
  }
  return res;
}

/**
 * Capture a single deterministic stage frame via `HeadlessExperimental.beginFrame`,
 * seamlessly falling back to `Page.captureScreenshot` on Chrome 132+/159+ `--headless=new`
 * builds that omit the `HeadlessExperimental` CDP domain.
 *
 * @param {RawCdpClient} cdp
 * @param {{ useBeginFrame: boolean }} captureState
 * @param {object} params
 * @param {number} params.frameTimeTicks
 * @param {number} params.interval
 * @param {{ format: "jpeg" | "png", quality?: number, optimizeForSpeed: true }} params.screenshotSpec
 * @param {number} params.width
 * @param {number} params.height
 * @param {string} params.label
 * @returns {Promise<Buffer>}
 */
async function captureStageFrame(
  cdp,
  captureState,
  { frameTimeTicks, interval, screenshotSpec, width, height, label },
) {
  if (captureState.useBeginFrame) {
    try {
      const frameResult = await cdp.send("HeadlessExperimental.beginFrame", {
        frameTimeTicks,
        interval,
        screenshot: screenshotSpec,
      });
      if (!frameResult?.screenshotData) {
        throw new Error(`Missing screenshotData from HeadlessExperimental.beginFrame (${label})`);
      }
      return Buffer.from(frameResult.screenshotData, "base64");
    } catch (err) {
      const msg = String(err?.message || "");
      if (msg.includes("-32601") || msg.includes("wasn't found")) {
        captureState.useBeginFrame = false;
      } else {
        throw err;
      }
    }
  }

  const shotParams = {
    format: screenshotSpec.format,
    optimizeForSpeed: true,
    // Emulation.setDeviceMetricsOverride already applies deviceScaleFactor; keep clip.scale=1 to avoid double-scaling!
    clip: { x: 0, y: 0, width, height, scale: 1 },
  };
  if (screenshotSpec.format === "jpeg" && typeof screenshotSpec.quality === "number") {
    shotParams.quality = screenshotSpec.quality;
  }
  const shotResult = await cdp.send("Page.captureScreenshot", shotParams);
  if (!shotResult?.data) {
    throw new Error(`Missing data from Page.captureScreenshot (${label})`);
  }
  return Buffer.from(shotResult.data, "base64");
}

/**
 * Poll Chrome DevTools `/json/list` until a page WebSocket URL is available.
 * @param {number} debugPort
 * @param {number} [timeoutMs=30000]
 * @returns {Promise<string>}
 */
async function waitForPageWebSocketUrl(debugPort, timeoutMs = 30000) {
  const deadline = Date.now() + timeoutMs;
  const endpoint = `http://127.0.0.1:${debugPort}/json/list`;

  while (Date.now() < deadline) {
    try {
      const resp = await fetch(endpoint, { signal: AbortSignal.timeout(2000) });
      if (resp.ok) {
        const targets = await resp.json();
        const pageTarget = Array.isArray(targets)
          ? targets.find((t) => t.type === "page" && t.webSocketDebuggerUrl)
          : null;
        if (pageTarget) {
          return pageTarget.webSocketDebuggerUrl;
        }
      }
    } catch {
      // Chrome still booting
    }
    await delay(150);
  }
  throw new Error(`Timed out waiting for Chrome DevTools target on 127.0.0.1:${debugPort}`);
}

/**
 * Attach persistent `error` and `close` tracking on FFmpeg stdin so an early FFmpeg
 * exit never crashes Node with an unhandled `EPIPE` error.
 * @param {import("node:stream").Writable} stdin
 * @returns {{ closed: boolean, error: Error | null }}
 */
function attachFfmpegStdinGuard(stdin) {
  const state = { closed: false, error: null };
  stdin.on("error", (err) => {
    state.error = err instanceof Error ? err : new Error(String(err));
    state.closed = true;
  });
  stdin.on("close", () => {
    state.closed = true;
  });
  return state;
}

/**
 * Write a binary frame buffer to FFmpeg stdin respecting backpressure, while racing
 * `drain` against `close` and `error` so early FFmpeg termination never hangs or throws EPIPE.
 * @param {import("node:stream").Writable} stdin
 * @param {Buffer} buffer
 * @param {{ closed: boolean, error: Error | null }} stdinState
 * @returns {Promise<void>}
 */
function writeFrameToFfmpeg(stdin, buffer, stdinState) {
  if (stdinState.error) {
    return Promise.reject(stdinState.error);
  }
  if (stdinState.closed || stdin.destroyed || stdin.writableEnded) {
    return Promise.reject(new Error("FFmpeg stdin closed unexpectedly before frame write"));
  }

  return new Promise((resolve, reject) => {
    let settled = false;
    const cleanup = () => {
      stdin.off("drain", onDrain);
      stdin.off("close", onClose);
      stdin.off("error", onError);
    };
    const finishResolve = () => {
      if (!settled) {
        settled = true;
        cleanup();
        resolve();
      }
    };
    const finishReject = (err) => {
      if (!settled) {
        settled = true;
        cleanup();
        reject(err);
      }
    };
    const onDrain = () => finishResolve();
    const onClose = () =>
      finishReject(
        stdinState.error || new Error("FFmpeg stdin closed while waiting for backpressure drain"),
      );
    const onError = (err) =>
      finishReject(err instanceof Error ? err : new Error(String(err)));

    stdin.once("error", onError);
    stdin.once("close", onClose);

    let ok;
    try {
      ok = stdin.write(buffer);
    } catch (writeErr) {
      finishReject(writeErr instanceof Error ? writeErr : new Error(String(writeErr)));
      return;
    }

    if (stdinState.error) {
      finishReject(stdinState.error);
      return;
    }

    if (ok) {
      finishResolve();
    } else {
      stdin.once("drain", onDrain);
    }
  });
}

/**
 * Manage 1-frame-in-flight overlapped writes with strict backpressure,
 * immediate error propagation on the next enqueue/flush, and ZERO unhandled
 * promise rejections if an in-flight write fails during the next frame capture.
 *
 * @param {(buffer: Buffer) => Promise<void>} writeFn
 * @returns {{
 *   enqueue: (buffer: Buffer) => Promise<void>,
 *   flush: () => Promise<void>,
 *   abort: () => Promise<void>,
 * }}
 */
export function createOverlappedFrameWriter(writeFn) {
  /** @type {Promise<void>} */
  let pendingWrite = Promise.resolve();
  /** @type {Error | null} */
  let pendingError = null;

  const awaitPending = async () => {
    await pendingWrite;
    if (pendingError) {
      const err = pendingError;
      pendingError = null;
      throw err;
    }
  };

  return {
    async enqueue(buffer) {
      await awaitPending();
      let nextPromise;
      try {
        nextPromise = Promise.resolve(writeFn(buffer));
      } catch (syncErr) {
        nextPromise = Promise.reject(syncErr);
      }
      pendingWrite = nextPromise.catch((err) => {
        pendingError = err instanceof Error ? err : new Error(String(err));
      });
    },

    async flush() {
      await awaitPending();
    },

    async abort() {
      await pendingWrite;
      pendingError = null;
    },
  };
}

/**
 * Parse CLI flags for `cdp_pipe.mjs`.
 * @param {string[]} argv
 * @returns {{
 *   bundlePath: string,
 *   outputPath: string,
 *   dryRun: boolean,
 *   port: number,
 *   profile: string,
 *   audioOverride: string | null,
 *   assetsRoot: string | null,
 *   audioCopyVerified: boolean,
 *   frameFormat: "jpeg" | "png",
 *   jpegQuality: number,
 *   preset: string
 * }}
 */
export function parseCliArgs(argv) {
  let bundlePath = "";
  let outputPath = "";
  let dryRun = false;
  let transparent = false;
  let explicitFrameFormat = false;
  let explicitJpegQuality = false;
  let explicitPreset = false;
  let port = 0;
  let profile = "6gb_studio";
  let audioOverride = null;
  let assetsRoot = null;
  let audioCopyVerified = false;
  let rawFrameFormat = "jpeg";
  let rawJpegQuality = DEFAULT_JPEG_QUALITY;
  let rawPreset = null;
  let rawPreviewFrames = null;
  let rawContactSheet = null;
  let rawRenderTier = null;
  let noAudio = false;

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--bundle" && i + 1 < argv.length) {
      bundlePath = argv[++i];
    } else if (arg === "--output" && i + 1 < argv.length) {
      outputPath = argv[++i];
    } else if (arg === "--dry-run") {
      dryRun = true;
    } else if (arg === "--transparent") {
      transparent = true;
    } else if (arg === "--port" && i + 1 < argv.length) {
      port = Number(argv[++i]);
    } else if (arg === "--profile" && i + 1 < argv.length) {
      profile = argv[++i];
    } else if (arg === "--audio" && i + 1 < argv.length) {
      audioOverride = argv[++i];
    } else if (arg === "--assets-root" && i + 1 < argv.length) {
      assetsRoot = argv[++i];
    } else if (arg === "--audio-copy-verified") {
      audioCopyVerified = true;
    } else if (arg === "--frame-format" && i + 1 < argv.length) {
      explicitFrameFormat = true;
      rawFrameFormat = argv[++i];
    } else if (arg === "--jpeg-quality" && i + 1 < argv.length) {
      explicitJpegQuality = true;
      rawJpegQuality = argv[++i];
    } else if (arg === "--preset" && i + 1 < argv.length) {
      explicitPreset = true;
      rawPreset = argv[++i];
    } else if (arg === "--preview-frames" && i + 1 < argv.length) {
      rawPreviewFrames = argv[++i];
    } else if (arg === "--contact-sheet" && i + 1 < argv.length) {
      rawContactSheet = argv[++i];
    } else if (arg === "--render-tier" && i + 1 < argv.length) {
      rawRenderTier = argv[++i];
    } else if (arg === "--no-audio") {
      noAudio = true;
    } else {
      throw new Error(`Unknown or incomplete CLI argument: ${arg}`);
    }
  }

  if (!bundlePath) {
    throw new Error("Missing required argument: --bundle <path>");
  }
  if (!outputPath) {
    throw new Error("Missing required argument: --output <mp4>");
  }
  if (!Number.isInteger(port) || port < 0 || port > 65535) {
    throw new Error(`Invalid --port value: ${port}`);
  }
  if (rawPreviewFrames !== null && rawContactSheet !== null) {
    throw new Error("Cannot combine --preview-frames and --contact-sheet in the same invocation");
  }

  if (transparent && explicitFrameFormat && resolveFrameFormat(rawFrameFormat) === "jpeg") {
    throw new Error(
      "Cannot combine --transparent with --frame-format jpeg (JPEG does not support alpha)",
    );
  }
  if (transparent && !explicitFrameFormat) {
    rawFrameFormat = "png";
  }
  if (transparent && rawPreviewFrames !== null) {
    const outExt = path.extname(outputPath).toLowerCase();
    if (outExt === ".jpg" || outExt === ".jpeg") {
      throw new Error(
        "Cannot combine --transparent with JPEG preview output (JPEG does not support alpha)",
      );
    }
  }
  const frameFormat = resolveFrameFormat(rawFrameFormat);
  const jpegQuality = resolveJpegQuality(rawJpegQuality);
  const preset = resolveX264Preset(profile, rawPreset);
  const previewFrames = rawPreviewFrames !== null ? parsePreviewFramesSpec(rawPreviewFrames) : null;
  const contactSheet = rawContactSheet !== null ? parseContactSheetSpec(rawContactSheet) : null;
  let renderTier = null;
  if (rawRenderTier !== null) {
    const tierKey = String(rawRenderTier).trim().toLowerCase();
    if (!RENDER_TIERS[tierKey]) {
      throw new Error(
        `Invalid --render-tier '${rawRenderTier}'; allowed: ${Object.keys(RENDER_TIERS).join(", ")}`,
      );
    }
    renderTier = tierKey;
  }

  return {
    bundlePath,
    outputPath,
    dryRun,
    transparent,
    noAudio,
    port,
    profile,
    audioOverride,
    assetsRoot,
    audioCopyVerified,
    frameFormat,
    jpegQuality,
    explicitJpegQuality,
    preset,
    explicitPreset,
    previewFrames,
    contactSheet,
    renderTier,
  };
}

/**
 * Gracefully terminate a child process (or its detached process group), escalating
 * from SIGTERM to SIGKILL after `graceMs` and awaiting process/group exit.
 * @param {import("node:child_process").ChildProcess | null} proc
 * @param {{ processGroup?: boolean, graceMs?: number }} [options]
 * @returns {Promise<void>}
 */
export async function terminateChildProcess(proc, { processGroup = false, graceMs = 3000 } = {}) {
  if (!proc) {
    return;
  }

  const hasGroup = processGroup && typeof proc.pid === "number" && proc.pid > 0;
  const isGroupAlive = () => {
    if (!hasGroup) {
      return false;
    }
    try {
      process.kill(-proc.pid, 0);
      return true;
    } catch (err) {
      return err?.code !== "ESRCH";
    }
  };
  const isMainAlive = () => proc.exitCode === null && proc.signalCode === null;

  if (!isMainAlive() && !isGroupAlive()) {
    return;
  }

  const sendSignal = (sig) => {
    try {
      if (hasGroup) {
        process.kill(-proc.pid, sig);
        return;
      }
      proc.kill(sig);
    } catch {
      try {
        proc.kill(sig);
      } catch {
        // Already exited
      }
    }
  };

  const waitForExit = (timeoutMs) =>
    new Promise((resolve) => {
      if (!isMainAlive()) {
        resolve(true);
        return;
      }
      const ac = new AbortController();
      const onClose = () => {
        ac.abort();
        resolve(true);
      };
      proc.once("close", onClose);
      delay(timeoutMs, undefined, { signal: ac.signal })
        .then(() => {
          proc.off("close", onClose);
          resolve(false);
        })
        .catch(() => {
          // Aborted because process exited
        });
    });

  const waitForGroupExit = async (timeoutMs) => {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      if (!isMainAlive() && !isGroupAlive()) {
        return true;
      }
      await delay(50);
    }
    return !isMainAlive() && !isGroupAlive();
  };

  sendSignal("SIGTERM");
  if (hasGroup) {
    const groupGone = await waitForGroupExit(graceMs);
    if (!groupGone || isMainAlive() || isGroupAlive()) {
      sendSignal("SIGKILL");
      await waitForGroupExit(1000);
    }
  } else {
    const exitedGracefully = await waitForExit(graceMs);
    if (!exitedGracefully && isMainAlive()) {
      sendSignal("SIGKILL");
      await waitForExit(1000);
    }
  }
}

/**
 * Execute either `--dry-run` inspection or full live diskless CDP -> FFmpeg render.
 * @param {string[]} argv
 */
export async function runCli(argv = process.argv.slice(2)) {
  const cli = parseCliArgs(argv);
  const absBundlePath = path.resolve(cli.bundlePath);
  const absOutputPath = cli.outputPath === "-" ? "-" : path.resolve(cli.outputPath);
  const absAudioOverride = cli.audioOverride ? path.resolve(cli.audioOverride) : null;
  const rawAssetsRoot = cli.assetsRoot || process.env.PERSIANCRAFT_ASSETS_ROOT || "";
  const absAssetsRoot = rawAssetsRoot ? path.resolve(rawAssetsRoot) : null;
  const rawJson = JSON.parse(fs.readFileSync(absBundlePath, "utf8"));
  const mode = cli.previewFrames
    ? "preview_frames"
    : cli.contactSheet
      ? "contact_sheet"
      : cli.transparent && absOutputPath === "-"
        ? "transparent_pipe"
        : "video";

  if (cli.audioOverride && isUnsafePathString(cli.audioOverride)) {
    throw new Error(`Blocked unsafe --audio override: ${cli.audioOverride}`);
  }
  const validated = validateBundle(rawJson, { assetsRoot: absAssetsRoot || undefined });
  const tierCfg = resolveRenderTierConfig(cli.renderTier, validated, {
    jpegQuality: cli.jpegQuality,
    explicitJpegQuality: cli.explicitJpegQuality,
    preset: cli.preset,
    explicitPreset: cli.explicitPreset,
  });

  if (
    cli.transparent &&
    (mode === "video" || mode === "contact_sheet") &&
    validated.width * validated.height > MAX_TRANSPARENT_FFMPEG_PIXELS
  ) {
    throw new Error(
      `Transparent FFmpeg ${mode} canvas ${validated.width}x${validated.height} ` +
        `(${validated.width * validated.height} px) exceeds 64 MiB RGBA decode limit ` +
        `(${MAX_TRANSPARENT_FFMPEG_PIXELS} px max); reduce canvas size or use --output - for transparent stdout pipe`,
    );
  }

  if (
    !cli.transparent &&
    !cli.dryRun &&
    (mode === "video" || mode === "contact_sheet") &&
    rawJson?.render_backend === "video_plate"
  ) {
    throw new Error(
      "video_plate rendering is executed directly in Python (persiancraft.providers.render.cdp_ffmpeg); " +
        "cdp_pipe.mjs no longer spawns a circular node -> python subprocess",
    );
  }

  const effectiveNoAudio = Boolean(cli.noAudio || rawJson?.no_audio === true);
  const effectiveAudio =
    effectiveNoAudio
      ? null
      : absAudioOverride !== null && absAudioOverride !== undefined
        ? absAudioOverride
        : validated.audioPath;

  const chromeBin = resolveChromeExecutable();
  const effectivePort = cli.port > 0 ? cli.port : 18765;
  const chromeFlags = buildChromeFlags(effectivePort, {
    width: validated.width,
    height: validated.height,
  });
  const ffmpegArgs =
    mode === "transparent_pipe"
      ? []
      : mode === "contact_sheet" && cli.contactSheet
        ? buildContactSheetFfmpegArgs({
            cols: cli.contactSheet.cols,
            rows: cli.contactSheet.rows,
            sourceWidth: tierCfg.outputWidth,
            frameFormat: cli.frameFormat,
            outputPath: cli.outputPath,
          })
        : buildFfmpegArgs({
            width: tierCfg.outputWidth,
            height: tierCfg.outputHeight,
            sourceWidth:
              tierCfg.tierId !== null
                ? Math.round(validated.width * tierCfg.deviceScaleFactor)
                : null,
            sourceHeight:
              tierCfg.tierId !== null
                ? Math.round(validated.height * tierCfg.deviceScaleFactor)
                : null,
            fps: tierCfg.fps,
            audioPath: effectiveAudio,
            outputPath: cli.outputPath,
            profile: cli.profile,
            audioCopyVerified: cli.audioCopyVerified,
            frameFormat: cli.frameFormat,
            preset: tierCfg.preset,
            noAudio: effectiveNoAudio,
          });

  if (cli.dryRun) {
    const report = {
      dry_run: true,
      diskless: true,
      mode,
      bundle_path: absBundlePath,
      output_path: cli.outputPath,
      render_host: "127.0.0.1",
      render_port: effectivePort,
      width: tierCfg.outputWidth,
      height: tierCfg.outputHeight,
      logical_width: validated.width,
      logical_height: validated.height,
      device_scale_factor: tierCfg.deviceScaleFactor,
      ...(tierCfg.tierId ? { render_tier: tierCfg.tierId } : {}),
      fps: tierCfg.fps,
      total_duration_ms: validated.totalDurationMs,
      frame_count: cli.previewFrames
        ? cli.previewFrames.length
        : cli.contactSheet
          ? cli.contactSheet.tileCount
          : tierCfg.frameCount,
      frame_format: cli.frameFormat,
      jpeg_quality: tierCfg.jpegQuality,
      preset: tierCfg.preset,
      chrome_bin: chromeBin,
      chrome_flags: chromeFlags,
      ffmpeg_args: mode === "preview_frames" || mode === "transparent_pipe" ? [] : ["ffmpeg", ...ffmpegArgs],
      ...(cli.previewFrames ? { preview_frames: cli.previewFrames } : {}),
      ...(cli.contactSheet
        ? {
            contact_sheet: {
              ...cli.contactSheet,
              timestamps_ms: computeContactSheetTimestamps(
                validated.totalDurationMs,
                cli.contactSheet.tileCount,
                tierCfg.fps,
                validated.bundle.beats,
              ),
            },
          }
        : {}),
    };
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
    return report;
  }

  // Live render: bind ephemeral localhost HTTP server, spawn Chrome (+ FFmpeg when needed, shell: false)
  const stageServer = await createStageServer(validated.assetAllowlist, cli.port);
  const debugPort = await allocateEphemeralPort();
  const chromeUserDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "persiancraft-chrome-"));
  const autoNoSandbox =
    process.env.PERSIANCRAFT_CHROME_NO_SANDBOX === "1" ||
    (typeof process.getuid === "function" &&
      process.getuid() === 0 &&
      process.env.PERSIANCRAFT_CHROME_NO_SANDBOX !== "0");
  const liveChromeFlags = buildChromeFlags(stageServer.port, {
    width: validated.width,
    height: validated.height,
    remoteDebuggingPort: debugPort,
    userDataDir: chromeUserDataDir,
    noSandbox: autoNoSandbox,
  });
  const stageUrl = `http://127.0.0.1:${stageServer.port}/templates/stage.html${
    cli.transparent ? "?transparent=1" : ""
  }`;

  let chromeProc = null;
  let ffmpegProc = null;
  let cdp = null;
  let frameWriter = null;
  const chromeStderrRing = createBoundedRingBuffer(DEFAULT_STDERR_RING_BYTES);

  const cleanupTempDir = () => {
    try {
      fs.rmSync(chromeUserDataDir, { recursive: true, force: true });
    } catch {
      // Best-effort temp profile cleanup
    }
  };

  const handleTerminationSignal = (signalName) => {
    if (cdp) {
      cdp.close();
    }
    if (chromeProc && typeof chromeProc.pid === "number" && chromeProc.pid > 0) {
      try {
        process.kill(-chromeProc.pid, "SIGKILL");
      } catch {
        try {
          chromeProc.kill("SIGKILL");
        } catch {
          // Already exited
        }
      }
    }
    if (ffmpegProc && ffmpegProc.exitCode === null && ffmpegProc.signalCode === null) {
      try {
        ffmpegProc.kill("SIGTERM");
      } catch {
        // Already exited
      }
    }
    if (typeof stageServer.server.closeAllConnections === "function") {
      stageServer.server.closeAllConnections();
    }
    stageServer.server.close();
    cleanupTempDir();
    process.exit(signalName === "SIGINT" ? 130 : 143);
  };

  process.once("SIGTERM", handleTerminationSignal);
  process.once("SIGINT", handleTerminationSignal);

  try {
    chromeProc = spawn(chromeBin, [...liveChromeFlags, stageUrl], {
      shell: false,
      detached: true,
      stdio: ["ignore", "ignore", "pipe"],
    });
    // Continuously drain Chrome stderr into a bounded 32 KiB ring buffer so pipe never stalls
    if (chromeProc.stderr) {
      chromeProc.stderr.on("data", (chunk) => chromeStderrRing.push(chunk));
    }

    const wsUrl = await waitForPageWebSocketUrl(debugPort);
    cdp = new RawCdpClient(wsUrl);
    await cdp.connect();

    await cdp.send("Page.enable");
    await cdp.send("Runtime.enable");
    await cdp.send("Emulation.setDeviceMetricsOverride", {
      width: validated.width,
      height: validated.height,
      deviceScaleFactor: tierCfg.deviceScaleFactor,
      mobile: false,
    });
    if (cli.transparent) {
      await cdp.send("Page.addScriptToEvaluateOnNewDocument", {
        source: "window.__SC_TRANSPARENT_HUD__ = true;",
      });
      await cdp.send("Emulation.setDefaultBackgroundColorOverride", {
        color: { r: 0, g: 0, b: 0, a: 0 },
      });
    }
    const captureState = { useBeginFrame: true };
    try {
      await cdp.send("HeadlessExperimental.enable");
    } catch {
      // Chrome 132+/159+ `--headless=new` omits HeadlessExperimental; fallback to Page.captureScreenshot
      captureState.useBeginFrame = false;
    }

    // Wait up to 5s for ES module stage initialization; fail explicitly on timeout or JS error
    const readyDeadline = Date.now() + STAGE_READY_TIMEOUT_MS;
    let stageReady = false;
    while (Date.now() < readyDeadline) {
      const check = await runStageExpression(
        cdp,
        "Boolean(window.__PERSIANCRAFT_READY__)",
        "stage ready probe",
      );
      if (check?.result?.value === true) {
        stageReady = true;
        break;
      }
      await delay(50);
    }
    if (!stageReady) {
      const chromeTail = chromeStderrRing.toString().slice(-800);
      throw new Error(
        `Timed out after ${STAGE_READY_TIMEOUT_MS}ms waiting for window.__PERSIANCRAFT_READY__` +
          (chromeTail ? `: ${chromeTail}` : ""),
      );
    }

    const bundleJsonLiteral = JSON.stringify(validated.bundle);
    await runStageExpression(
      cdp,
      `window.__PERSIANCRAFT_LOAD__(JSON.parse(${JSON.stringify(bundleJsonLiteral)}))`,
      "__PERSIANCRAFT_LOAD__",
    );
    await runStageExpression(
      cdp,
      "window.__PERSIANCRAFT_WAIT_READY__ ? window.__PERSIANCRAFT_WAIT_READY__() : true",
      "__PERSIANCRAFT_WAIT_READY__",
      { awaitPromise: true },
    );
    if (cli.transparent) {
      await runStageExpression(
        cdp,
        'window.__SC_TRANSPARENT_HUD__ = true; document.documentElement.style.background = "transparent"; document.body.style.background = "transparent";',
        "set transparent stage background",
      );
    }

    const frameIntervalMs = 1000 / tierCfg.fps;
    const baseTicksMs = Date.now();

    // Mode 1: `--preview-frames` — capture exact timestamps directly to disk (ZERO FFmpeg spawn!)
    if (mode === "preview_frames" && cli.previewFrames) {
      const outExt = path.extname(cli.outputPath).toLowerCase();
      const previewFormat =
        outExt === ".png"
          ? "png"
          : outExt === ".jpg" || outExt === ".jpeg"
            ? "jpeg"
            : cli.frameFormat;
      const previewSpec = buildBeginFrameScreenshotSpec(previewFormat, tierCfg.jpegQuality);
      const effectiveExt = outExt || (previewFormat === "png" ? ".png" : ".jpg");
      const outDir = path.dirname(path.resolve(cli.outputPath));
      const outStem = path.basename(cli.outputPath, outExt);
      fs.mkdirSync(outDir, { recursive: true });

      /** @type {string[]} */
      const writtenPaths = [];
      for (let idx = 0; idx < cli.previewFrames.length; idx += 1) {
        const ms = cli.previewFrames[idx];
        await runStageExpression(
          cdp,
          `window.__PERSIANCRAFT_SEEK__(${ms})`,
          `__PERSIANCRAFT_SEEK__(${ms})`,
        );
        const frameBuf = await captureStageFrame(cdp, captureState, {
          frameTimeTicks: baseTicksMs + idx * Math.max(frameIntervalMs, 16.667),
          interval: frameIntervalMs,
          screenshotSpec: previewSpec,
          width: validated.width,
          height: validated.height,
          label: `preview ${ms}ms`,
        });
        const destPath =
          cli.previewFrames.length === 1
            ? cli.outputPath
            : path.join(outDir, `${outStem}_f${String(ms).padStart(4, "0")}ms${effectiveExt}`);
        fs.writeFileSync(destPath, frameBuf);
        writtenPaths.push(destPath);
      }

      const result = {
        dry_run: false,
        diskless: false,
        mode: "preview_frames",
        output_path: writtenPaths[0],
        output_paths: writtenPaths,
        frame_count: writtenPaths.length,
        timestamps_ms: cli.previewFrames,
        frame_format: previewFormat,
      };
      process.stdout.write(`${JSON.stringify(result)}\n`);
      return result;
    }

    if (mode === "transparent_pipe") {
      const screenshotSpec = buildBeginFrameScreenshotSpec("png", tierCfg.jpegQuality);
      const stdoutState = attachFfmpegStdinGuard(process.stdout);
      for (let frameIdx = 0; frameIdx < tierCfg.frameCount; frameIdx += 1) {
        const timeMs = Number((frameIdx * frameIntervalMs).toFixed(3));
        await runStageExpression(
          cdp,
          `window.__PERSIANCRAFT_SEEK__(${timeMs})`,
          `__PERSIANCRAFT_SEEK__(${timeMs})`,
        );
        const frameBuffer = await captureStageFrame(cdp, captureState, {
          frameTimeTicks: baseTicksMs + timeMs,
          interval: frameIntervalMs,
          screenshotSpec,
          width: validated.width,
          height: validated.height,
          label: `transparent frame ${frameIdx}`,
        });
        await writeFrameToFfmpeg(process.stdout, frameBuffer, stdoutState);
      }
      const pipeResult = {
        dry_run: false,
        diskless: true,
        mode: "transparent_pipe",
        output_path: "-",
        frame_count: tierCfg.frameCount,
        fps: tierCfg.fps,
        frame_format: "png",
        ...(tierCfg.tierId ? { render_tier: tierCfg.tierId } : {}),
      };
      process.stderr.write(`${JSON.stringify(pipeResult)}\n`);
      return pipeResult;
    }

    // Ensure output parent directory exists before FFmpeg spawn
    fs.mkdirSync(path.dirname(path.resolve(cli.outputPath)), { recursive: true });

    // Mode 2: `--contact-sheet` — capture cols*rows evenly spaced frames and pipe into 1 FFmpeg tile pass
    if (mode === "contact_sheet" && cli.contactSheet) {
      const timestamps = computeContactSheetTimestamps(
        validated.totalDurationMs,
        cli.contactSheet.tileCount,
        tierCfg.fps,
        validated.bundle.beats,
      );
      const screenshotSpec = buildBeginFrameScreenshotSpec(cli.frameFormat, tierCfg.jpegQuality);

      ffmpegProc = spawn("ffmpeg", ffmpegArgs, {
        shell: false,
        stdio: ["pipe", "ignore", "pipe"],
      });

      const ffmpegStdinState = attachFfmpegStdinGuard(ffmpegProc.stdin);
      const ffmpegStderrRing = createBoundedRingBuffer(DEFAULT_STDERR_RING_BYTES);
      if (ffmpegProc.stderr) {
        ffmpegProc.stderr.on("data", (chunk) => ffmpegStderrRing.push(chunk));
      }

      const ffmpegExitPromise = new Promise((resolve, reject) => {
        ffmpegProc.once("error", reject);
        ffmpegProc.once("close", (code) => {
          if (code === 0) {
            resolve();
          } else {
            const stderrText = ffmpegStderrRing.toString().slice(-1500);
            reject(new Error(`FFmpeg contact-sheet exited with code ${code}: ${stderrText}`));
          }
        });
      });
      ffmpegExitPromise.catch(() => {});

      frameWriter = createOverlappedFrameWriter((frameBuffer) =>
        writeFrameToFfmpeg(ffmpegProc.stdin, frameBuffer, ffmpegStdinState),
      );

      for (let idx = 0; idx < timestamps.length; idx += 1) {
        const ms = timestamps[idx];
        await runStageExpression(
          cdp,
          `window.__PERSIANCRAFT_SEEK__(${ms})`,
          `__PERSIANCRAFT_SEEK__(${ms})`,
        );
        const frameBuffer = await captureStageFrame(cdp, captureState, {
          frameTimeTicks: baseTicksMs + idx * Math.max(frameIntervalMs, 16.667),
          interval: frameIntervalMs,
          screenshotSpec,
          width: validated.width,
          height: validated.height,
          label: `contact sheet tile ${idx}`,
        });
        await frameWriter.enqueue(frameBuffer);
      }

      await frameWriter.flush();
      ffmpegProc.stdin.end();
      await ffmpegExitPromise;

      const result = {
        dry_run: false,
        diskless: true,
        mode: "contact_sheet",
        output_path: cli.outputPath,
        cols: cli.contactSheet.cols,
        rows: cli.contactSheet.rows,
        tile_count: cli.contactSheet.tileCount,
        timestamps_ms: timestamps,
        frame_format: cli.frameFormat,
      };
      process.stdout.write(`${JSON.stringify(result)}\n`);
      return result;
    }

    // Mode 3: Full diskless video render — spawn FFmpeg strictly with shell: false; zero PNGs on disk
    ffmpegProc = spawn("ffmpeg", ffmpegArgs, {
      shell: false,
      stdio: ["pipe", "ignore", "pipe"],
    });

    const ffmpegStdinState = attachFfmpegStdinGuard(ffmpegProc.stdin);
    const ffmpegStderrRing = createBoundedRingBuffer(DEFAULT_STDERR_RING_BYTES);
    if (ffmpegProc.stderr) {
      ffmpegProc.stderr.on("data", (chunk) => ffmpegStderrRing.push(chunk));
    }

    const ffmpegExitPromise = new Promise((resolve, reject) => {
      ffmpegProc.once("error", reject);
      ffmpegProc.once("close", (code) => {
        if (code === 0) {
          resolve();
        } else {
          const stderrText = ffmpegStderrRing.toString().slice(-1500);
          reject(new Error(`FFmpeg exited with code ${code}: ${stderrText}`));
        }
      });
    });
    // Prevent unhandled rejection if the frame loop aborts before awaiting ffmpegExitPromise.
    ffmpegExitPromise.catch(() => {});

    const screenshotSpec = buildBeginFrameScreenshotSpec(cli.frameFormat, tierCfg.jpegQuality);
    frameWriter = createOverlappedFrameWriter((frameBuffer) =>
      writeFrameToFfmpeg(ffmpegProc.stdin, frameBuffer, ffmpegStdinState),
    );

    for (let frameIdx = 0; frameIdx < tierCfg.frameCount; frameIdx += 1) {
      const timeMs = Number((frameIdx * frameIntervalMs).toFixed(3));
      await runStageExpression(
        cdp,
        `window.__PERSIANCRAFT_SEEK__(${timeMs})`,
        `__PERSIANCRAFT_SEEK__(${timeMs})`,
      );

      const frameBuffer = await captureStageFrame(cdp, captureState, {
        frameTimeTicks: baseTicksMs + timeMs,
        interval: frameIntervalMs,
        screenshotSpec,
        width: validated.width,
        height: validated.height,
        label: `frame ${frameIdx}`,
      });
      await frameWriter.enqueue(frameBuffer);
    }

    await frameWriter.flush();
    ffmpegProc.stdin.end();
    await ffmpegExitPromise;

    const result = {
      dry_run: false,
      diskless: true,
      mode: "video",
      output_path: cli.outputPath,
      width: tierCfg.outputWidth,
      height: tierCfg.outputHeight,
      frame_count: tierCfg.frameCount,
      fps: tierCfg.fps,
      frame_format: cli.frameFormat,
      preset: tierCfg.preset,
      ...(tierCfg.tierId ? { render_tier: tierCfg.tierId } : {}),
    };
    process.stdout.write(`${JSON.stringify(result)}\n`);
    return result;
  } finally {
    try {
      if (cdp) {
        cdp.close();
      }
      if (ffmpegProc && ffmpegProc.stdin && !ffmpegProc.stdin.destroyed) {
        try {
          ffmpegProc.stdin.destroy();
        } catch {
          // Best-effort stdin teardown
        }
      }
      if (frameWriter) {
        await frameWriter.abort();
      }
      await terminateChildProcess(ffmpegProc, { processGroup: false, graceMs: 3000 });
      await terminateChildProcess(chromeProc, { processGroup: true, graceMs: 3000 });
      await stageServer.close();
      cleanupTempDir();
    } finally {
      process.off("SIGTERM", handleTerminationSignal);
      process.off("SIGINT", handleTerminationSignal);
    }
  }
}

const isMainModule =
  process.argv[1] && path.resolve(process.argv[1]) === path.resolve(__filename);

if (isMainModule) {
  runCli().catch((err) => {
    process.stderr.write(`ERROR: ${err.message}\n`);
    process.exit(1);
  });
}

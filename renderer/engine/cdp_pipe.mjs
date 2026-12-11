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
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const RENDERER_ROOT = path.resolve(__dirname, "..");
const TEMPLATES_DIR = path.resolve(RENDERER_ROOT, "templates");
const ENGINE_DIR = path.resolve(RENDERER_ROOT, "engine");

const RUNTIME_PROFILES = Object.freeze({
  "4gb_safe": Object.freeze({ x264Threads: 2, x264RcLookahead: 20 }),
  "6gb_studio": Object.freeze({ x264Threads: 3, x264RcLookahead: 30 }),
});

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
});

/**
 * Resolve Chrome binary path from `CHROME_BIN` env var or standard Linux defaults.
 * @returns {string}
 */
export function resolveChromeBinary() {
  if (process.env.CHROME_BIN && process.env.CHROME_BIN.trim()) {
    return process.env.CHROME_BIN.trim();
  }
  const candidates = [
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ];
  for (const bin of candidates) {
    if (fs.existsSync(bin)) {
      return bin;
    }
  }
  return "google-chrome";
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
  return candidate;
}

/**
 * Validate and normalize a PersianCraft render bundle JSON object.
 * Throws descriptive errors on invalid structure or forbidden asset paths.
 *
 * @param {unknown} rawBundle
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
export function validateBundle(rawBundle) {
  if (!rawBundle || typeof rawBundle !== "object" || Array.isArray(rawBundle)) {
    throw new Error("Bundle JSON must be an object");
  }

  const graph = rawBundle.composition_graph || rawBundle.graph || rawBundle;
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
  if (!Number.isFinite(totalDurationMs) || totalDurationMs <= 0) {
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

  const assetAllowlist = new Map();
  const rawAssets = rawBundle.assets;
  if (rawAssets && typeof rawAssets === "object" && !Array.isArray(rawAssets)) {
    for (const [key, diskPath] of Object.entries(rawAssets)) {
      if (isUnsafePathString(key) || typeof diskPath !== "string" || isUnsafePathString(diskPath)) {
        throw new Error(`Blocked unsafe bundle asset entry: ${key}`);
      }
      const normalizedKey = key.replace(/^\/+/, "");
      assetAllowlist.set(normalizedKey, path.resolve(diskPath));
    }
  }

  const rawAudio = rawBundle.audio_path ?? null;
  let audioPath = null;
  if (rawAudio !== null && rawAudio !== undefined && String(rawAudio).trim() !== "") {
    const audioStr = String(rawAudio).trim();
    if (isUnsafePathString(audioStr)) {
      throw new Error(`Blocked unsafe audio_path: ${audioStr}`);
    }
    audioPath = audioStr;
  }

  const frameCount = Math.max(1, Math.ceil((totalDurationMs / 1000) * fps));

  return {
    graph,
    timeline: rawBundle.word_timeline || rawBundle.timeline || null,
    width,
    height,
    fps,
    totalDurationMs,
    frameCount,
    audioPath,
    assetAllowlist,
    bundle: rawBundle,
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
 * @returns {string[]}
 */
export function buildChromeFlags(
  renderPort,
  { width = 1080, height = 1920, remoteDebuggingPort = null } = {},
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
export function buildFfmpegArgs({
  width = 1080,
  height = 1920,
  fps = 60,
  audioPath = null,
  outputPath,
  profile = "6gb_studio",
}) {
  if (!outputPath || typeof outputPath !== "string") {
    throw new Error("outputPath is required");
  }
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

  const args = [
    "-y",
    "-f",
    "image2pipe",
    "-vcodec",
    "png",
    "-framerate",
    String(fps),
    "-i",
    "pipe:0",
  ];

  if (audioPath) {
    args.push("-i", String(audioPath));
  } else {
    args.push("-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000");
  }

  args.push(
    "-vf",
    `scale=${width}:${height}:flags=lanczos`,
    "-c:v",
    "libx264",
    "-pix_fmt",
    "yuv420p",
    "-colorspace",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
    "-x264-params",
    x264Params,
    "-maxrate",
    "8M",
    "-bufsize",
    "8M",
    "-c:a",
    "aac",
    "-b:a",
    "192k",
    "-ar",
    "48000",
    "-ac",
    "2",
    "-af",
    "aresample=async=1:first_pts=0",
    "-movflags",
    "+faststart",
    "-shortest",
    String(outputPath),
  );

  return args;
}

/**
 * Start a strictly `127.0.0.1`-bound ephemeral HTTP server serving ONLY:
 * - `/templates/*` (from `renderer/templates/`)
 * - `/engine/*` (from `renderer/engine/`)
 * - `/assets/*` (strictly whitelisted bundle asset paths)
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
    if (pathname === "/" || pathname === "/stage.html") {
      filePath = path.join(TEMPLATES_DIR, "stage.html");
    } else if (pathname.startsWith("/templates/")) {
      filePath = resolveSafeSubpath(TEMPLATES_DIR, pathname.slice("/templates/".length));
    } else if (pathname.startsWith("/engine/")) {
      filePath = resolveSafeSubpath(ENGINE_DIR, pathname.slice("/engine/".length));
    } else if (pathname.startsWith("/assets/")) {
      const key = pathname.slice("/assets/".length);
      if (!isUnsafePathString(key) && assetAllowlist.has(key)) {
        filePath = assetAllowlist.get(key);
      }
    }

    if (!filePath || !fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
      res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Not Found");
      return;
    }

    const ext = path.extname(filePath).toLowerCase();
    const contentType = MIME_TYPES[ext] || "application/octet-stream";
    res.writeHead(200, {
      "Content-Type": contentType,
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
      "Content-Security-Policy": "default-src 'self' 'unsafe-inline' data:; connect-src 'self';",
    });

    if (req.method === "HEAD") {
      res.end();
      return;
    }

    const stream = fs.createReadStream(filePath);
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
        server.close(() => resolve());
      }),
  };
}

/**
 * Minimal pure Node 22 WebSocket client for Chrome DevTools Protocol (CDP).
 */
class RawCdpClient {
  /**
   * @param {string} wsUrl
   */
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.nextId = 1;
    this.pending = new Map();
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
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) {
          reject(new Error(`CDP error (${msg.error.code}): ${msg.error.message}`));
        } else {
          resolve(msg.result);
        }
      }
    });
  }

  /**
   * @param {string} method
   * @param {object} [params={}]
   * @returns {Promise<any>}
   */
  send(method, params = {}) {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return Promise.reject(new Error("CDP WebSocket is not open"));
    }
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  close() {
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
 * Poll Chrome DevTools `/json/list` until a page WebSocket URL is available.
 * @param {number} debugPort
 * @param {number} [timeoutMs=15000]
 * @returns {Promise<string>}
 */
async function waitForPageWebSocketUrl(debugPort, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  const endpoint = `http://127.0.0.1:${debugPort}/json/list`;

  while (Date.now() < deadline) {
    try {
      const resp = await fetch(endpoint);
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
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`Timed out waiting for Chrome DevTools target on 127.0.0.1:${debugPort}`);
}

/**
 * Write a binary frame buffer to FFmpeg stdin respecting Node stream backpressure.
 * @param {import("node:stream").Writable} stdin
 * @param {Buffer} buffer
 * @returns {Promise<void>}
 */
function writeFrameToStdin(stdin, buffer) {
  return new Promise((resolve, reject) => {
    const onError = (err) => reject(err);
    stdin.once("error", onError);
    const ok = stdin.write(buffer, () => {
      stdin.off("error", onError);
    });
    if (ok) {
      stdin.off("error", onError);
      resolve();
    } else {
      stdin.once("drain", () => {
        stdin.off("error", onError);
        resolve();
      });
    }
  });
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
 *   audioOverride: string | null
 * }}
 */
export function parseCliArgs(argv) {
  let bundlePath = "";
  let outputPath = "";
  let dryRun = false;
  let port = 0;
  let profile = "6gb_studio";
  let audioOverride = null;

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--bundle" && i + 1 < argv.length) {
      bundlePath = argv[++i];
    } else if (arg === "--output" && i + 1 < argv.length) {
      outputPath = argv[++i];
    } else if (arg === "--dry-run") {
      dryRun = true;
    } else if (arg === "--port" && i + 1 < argv.length) {
      port = Number(argv[++i]);
    } else if (arg === "--profile" && i + 1 < argv.length) {
      profile = argv[++i];
    } else if (arg === "--audio" && i + 1 < argv.length) {
      audioOverride = argv[++i];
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

  return { bundlePath, outputPath, dryRun, port, profile, audioOverride };
}

/**
 * Execute either `--dry-run` inspection or full live diskless CDP -> FFmpeg render.
 * @param {string[]} argv
 */
export async function runCli(argv = process.argv.slice(2)) {
  const cli = parseCliArgs(argv);
  const absBundlePath = path.resolve(cli.bundlePath);
  const rawJson = JSON.parse(fs.readFileSync(absBundlePath, "utf8"));
  const validated = validateBundle(rawJson);
  const effectiveAudio = cli.audioOverride || validated.audioPath;

  const chromeBin = resolveChromeBinary();
  const effectivePort = cli.port > 0 ? cli.port : 18765;
  const chromeFlags = buildChromeFlags(effectivePort, {
    width: validated.width,
    height: validated.height,
  });
  const ffmpegArgs = buildFfmpegArgs({
    width: validated.width,
    height: validated.height,
    fps: validated.fps,
    audioPath: effectiveAudio,
    outputPath: cli.outputPath,
    profile: cli.profile,
  });

  if (cli.dryRun) {
    const report = {
      dry_run: true,
      diskless: true,
      bundle_path: absBundlePath,
      output_path: cli.outputPath,
      render_host: "127.0.0.1",
      render_port: effectivePort,
      width: validated.width,
      height: validated.height,
      fps: validated.fps,
      total_duration_ms: validated.totalDurationMs,
      frame_count: validated.frameCount,
      chrome_bin: chromeBin,
      chrome_flags: chromeFlags,
      ffmpeg_args: ["ffmpeg", ...ffmpegArgs],
    };
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
    return report;
  }

  // Live render: bind ephemeral localhost HTTP server, spawn Chrome + FFmpeg (shell: false)
  const stageServer = await createStageServer(validated.assetAllowlist, cli.port);
  const debugPort = stageServer.port + 1;
  const liveChromeFlags = buildChromeFlags(stageServer.port, {
    width: validated.width,
    height: validated.height,
    remoteDebuggingPort: debugPort,
  });
  const stageUrl = `http://127.0.0.1:${stageServer.port}/templates/stage.html`;

  let chromeProc = null;
  let ffmpegProc = null;
  let cdp = null;

  try {
    chromeProc = spawn(chromeBin, [...liveChromeFlags, stageUrl], {
      shell: false,
      stdio: ["ignore", "ignore", "pipe"],
    });

    const wsUrl = await waitForPageWebSocketUrl(debugPort);
    cdp = new RawCdpClient(wsUrl);
    await cdp.connect();

    await cdp.send("Page.enable");
    await cdp.send("Runtime.enable");
    await cdp.send("Emulation.setDeviceMetricsOverride", {
      width: validated.width,
      height: validated.height,
      deviceScaleFactor: 1,
      mobile: true,
    });

    // Wait for ES module stage initialization
    for (let attempt = 0; attempt < 100; attempt += 1) {
      const check = await cdp.send("Runtime.evaluate", {
        expression: "Boolean(window.__PERSIANCRAFT_READY__)",
        returnByValue: true,
      });
      if (check?.result?.value === true) {
        break;
      }
      await new Promise((r) => setTimeout(r, 50));
    }

    const bundleJsonLiteral = JSON.stringify(validated.bundle);
    await cdp.send("Runtime.evaluate", {
      expression: `window.__PERSIANCRAFT_LOAD__(${bundleJsonLiteral})`,
      returnByValue: true,
    });

    // Spawn FFmpeg strictly with shell: false; zero intermediate PNGs on disk
    ffmpegProc = spawn("ffmpeg", ffmpegArgs, {
      shell: false,
      stdio: ["pipe", "ignore", "pipe"],
    });

    const ffmpegStderrChunks = [];
    ffmpegProc.stderr.on("data", (chunk) => ffmpegStderrChunks.push(chunk));

    const ffmpegExitPromise = new Promise((resolve, reject) => {
      ffmpegProc.once("error", reject);
      ffmpegProc.once("close", (code) => {
        if (code === 0) {
          resolve();
        } else {
          const stderrText = Buffer.concat(ffmpegStderrChunks).toString("utf8").slice(-1500);
          reject(new Error(`FFmpeg exited with code ${code}: ${stderrText}`));
        }
      });
    });

    const frameIntervalMs = 1000 / validated.fps;
    const baseTicksMs = Date.now();

    for (let frameIdx = 0; frameIdx < validated.frameCount; frameIdx += 1) {
      const timeMs = Number((frameIdx * frameIntervalMs).toFixed(3));
      await cdp.send("Runtime.evaluate", {
        expression: `window.__PERSIANCRAFT_SEEK__(${timeMs})`,
        returnByValue: true,
      });

      const frameResult = await cdp.send("HeadlessExperimental.beginFrame", {
        frameTimeTicks: baseTicksMs + timeMs,
        interval: frameIntervalMs,
        screenshot: { format: "png" },
      });

      if (!frameResult?.screenshotData) {
        throw new Error(`Missing screenshotData from HeadlessExperimental.beginFrame at frame ${frameIdx}`);
      }

      const pngBuffer = Buffer.from(frameResult.screenshotData, "base64");
      await writeFrameToStdin(ffmpegProc.stdin, pngBuffer);
    }

    ffmpegProc.stdin.end();
    await ffmpegExitPromise;

    const result = {
      dry_run: false,
      diskless: true,
      output_path: cli.outputPath,
      frame_count: validated.frameCount,
      fps: validated.fps,
    };
    process.stdout.write(`${JSON.stringify(result)}\n`);
    return result;
  } finally {
    if (cdp) {
      cdp.close();
    }
    if (chromeProc && !chromeProc.killed) {
      chromeProc.kill("SIGKILL");
    }
    if (ffmpegProc && !ffmpegProc.killed) {
      ffmpegProc.kill("SIGTERM");
    }
    await stageServer.close();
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

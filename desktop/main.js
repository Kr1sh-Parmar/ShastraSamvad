// Electron shell: starts the Python backend, shows a splash while models load,
// then shows the kiosk UI that FastAPI serves. Backend lives and dies with the app.
const { app, BrowserWindow, session } = require("electron");
const { spawn } = require("child_process");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
const PORT = 8000;
const URL = `http://127.0.0.1:${PORT}/`;
const PYTHON = process.platform === "win32"
  ? path.join(ROOT, "venv", "Scripts", "python.exe")
  : path.join(ROOT, "venv", "bin", "python");
// Kiosk (fullscreen, no chrome) on the Jetson, a normal window on the laptop.
const KIOSK = process.argv.includes("--kiosk");

let backend = null;
let quitting = false;
let win = null;

function startBackend() {
  backend = spawn(PYTHON,
    ["-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", String(PORT)],
    // SHASTRA_EMBEDDED passes through from the environment: Linux defaults to 1.
    { cwd: ROOT, stdio: "inherit",
      env: { ...process.env, SHASTRA_EMBEDDED: process.env.SHASTRA_EMBEDDED
        ?? (process.platform === "linux" ? "1" : "0"),
        // All HF model dirs fetched (scripts/07_fetch_models.py) means no hub
        // lookups at all; otherwise a dev checkout still downloads on first use.
        ...(["bge-small-en-v1.5", "nli-deberta-v3-small", "faster-whisper-base"]
            .every((d) => require("fs").existsSync(path.join(ROOT, "models", d)))
          ? { HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1" } : {}) } });
  backend.on("exit", (code) => {
    backend = null;
    if (quitting) return;
    // ponytail: fixed 3s respawn, no backoff; add backoff if crash-loops show up on device
    console.error(`backend exited (${code}), restarting in 3s`);
    win?.loadFile(path.join(__dirname, "splash.html"));
    setTimeout(() => { startBackend(); waitForBackend(); }, 3000);
  });
}

// /health only answers once FastAPI's lifespan has warmed every model.
async function waitForBackend() {
  while (!quitting && backend) {
    try {
      if ((await fetch(URL + "health")).ok) return win?.loadURL(URL);
    } catch {}
    await new Promise((r) => setTimeout(r, 1000));
  }
}

app.whenReady().then(() => {
  // Mic for STT and barge-in; nothing else gets permission.
  session.defaultSession.setPermissionRequestHandler((_wc, perm, cb) => cb(perm === "media"));
  session.defaultSession.setPermissionCheckHandler((_wc, perm) => perm === "media");

  win = new BrowserWindow({
    width: 1024, height: 600, kiosk: KIOSK, autoHideMenuBar: true,
    backgroundColor: "#14110e",
  });
  win.loadFile(path.join(__dirname, "splash.html"));
  startBackend();
  waitForBackend();
});

app.on("before-quit", () => { quitting = true; backend?.kill(); });
app.on("window-all-closed", () => app.quit());

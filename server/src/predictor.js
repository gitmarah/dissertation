// Talks to ml/worker.py: one long-running Python process that keeps
// MediaPipe and the model loaded, so a capture is not slowed down by
// starting Python and importing its libraries each time.
const { spawn } = require("child_process");
const path = require("path");
const readline = require("readline");

const WORKER_SCRIPT = path.join(__dirname, "..", "..", "ml", "worker.py");
const TIMEOUT_MS = 60_000;

let worker = null;
let nextId = 1;
const pending = new Map(); // id -> { resolve, reject, timer, proc }

function start() {
  const proc = spawn("python", [WORKER_SCRIPT]);
  worker = proc;

  readline.createInterface({ input: proc.stdout }).on("line", (line) => {
    let message;
    try {
      message = JSON.parse(line);
    } catch {
      console.log("[worker]", line);
      return;
    }
    if (message.ready) {
      console.log("Prediction worker ready");
      return;
    }
    const entry = pending.get(message.id);
    if (!entry) return;
    pending.delete(message.id);
    clearTimeout(entry.timer);
    if (message.error) {
      entry.reject(new Error(message.error));
    } else {
      entry.resolve(message.result);
    }
  });

  proc.stderr.on("data", (data) => process.stderr.write(data));
  proc.stdin.on("error", () => {}); // reported through "exit"

  const fail = (reason) => {
    if (worker === proc) worker = null; // next request starts a new one
    for (const [id, entry] of pending) {
      if (entry.proc !== proc) continue;
      pending.delete(id);
      clearTimeout(entry.timer);
      entry.reject(new Error(reason));
    }
  };
  proc.on("error", (err) => fail(`Prediction worker failed to start: ${err.message}`));
  proc.on("exit", (code) => {
    console.error(`Prediction worker exited (code ${code})`);
    fail("Prediction worker stopped");
  });
}

function predict(imagePath, hint) {
  if (!worker) start();
  const proc = worker;
  return new Promise((resolve, reject) => {
    const id = nextId++;
    const timer = setTimeout(() => {
      pending.delete(id);
      reject(new Error("Prediction timed out"));
      proc.kill(); // a stuck worker is replaced on the next request
    }, TIMEOUT_MS);
    pending.set(id, { resolve, reject, timer, proc });
    proc.stdin.write(
      JSON.stringify({ id, image: path.resolve(imagePath), hint }) + "\n"
    );
  });
}

module.exports = { start, predict };

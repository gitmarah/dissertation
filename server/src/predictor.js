// Talks to ml/inference/worker.py: one long-running Python process that keeps
// MediaPipe and the model loaded, so a capture is not slowed down by
// starting Python and importing its libraries each time.
//
// Requests and answers are JSON objects, one per line. Each request has an id,
// and the worker's answer repeats it, so answers can be matched to requests.
const { spawn } = require("child_process");
const path = require("path");
const readline = require("readline");

const WORKER_SCRIPT = path.join(__dirname, "..", "..", "ml", "inference", "worker.py");
const TIMEOUT_MS = 60_000;

let currentWorker = null; // the running Python process, or null
let nextId = 1;
const pendingRequests = new Map(); // id -> { resolve, reject, timer, worker }

// Removes a request from the waiting list and returns it (undefined if it is
// not there, e.g. because it already timed out).
function takePendingRequest(id) {
  const request = pendingRequests.get(id);
  if (request) {
    pendingRequests.delete(id);
    clearTimeout(request.timer);
  }
  return request;
}

// Handles one line printed by the worker.
function handleWorkerLine(line) {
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

  const request = takePendingRequest(message.id);
  if (!request) return;
  if (message.error) {
    request.reject(new Error(message.error));
  } else {
    request.resolve(message.result);
  }
}

// Called when a worker stops: fails every request that was waiting for it.
function handleWorkerStopped(worker, reason) {
  if (currentWorker === worker) currentWorker = null; // next request starts a new one
  for (const [id, request] of pendingRequests) {
    if (request.worker !== worker) continue;
    takePendingRequest(id);
    request.reject(new Error(reason));
  }
}

function start() {
  const worker = spawn("python", [WORKER_SCRIPT]);
  currentWorker = worker;

  readline.createInterface({ input: worker.stdout }).on("line", handleWorkerLine);
  worker.stderr.on("data", (data) => process.stderr.write(data));
  worker.stdin.on("error", () => {}); // reported through "exit"

  worker.on("error", (err) =>
    handleWorkerStopped(worker, `Prediction worker failed to start: ${err.message}`)
  );
  worker.on("exit", (code) => {
    console.error(`Prediction worker exited (code ${code})`);
    handleWorkerStopped(worker, "Prediction worker stopped");
  });
}

// Asks the worker to classify an image. `landmarks` are the browser's 21
// [x, y] points, or null to detect the hand in the image instead.
function predict(imagePath, landmarks) {
  if (!currentWorker) start();
  const worker = currentWorker;

  return new Promise((resolve, reject) => {
    const id = nextId++;
    const timer = setTimeout(() => {
      pendingRequests.delete(id);
      reject(new Error("Prediction timed out"));
      worker.kill(); // a stuck worker is replaced on the next request
    }, TIMEOUT_MS);
    pendingRequests.set(id, { resolve, reject, timer, worker });

    const request = { id, image: path.resolve(imagePath), landmarks };
    worker.stdin.write(JSON.stringify(request) + "\n");
  });
}

module.exports = { start, predict };

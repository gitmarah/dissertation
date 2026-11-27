// Prototype backend: receives one captured webcam frame, runs ml/predict.py on
// it and returns {success, prediction, confidence}. The uploaded image is
// deleted as soon as inference finishes.

const express = require("express");
const multer = require("multer");
const cors = require("cors");
const path = require("path");
const fs = require("fs");
const { spawn } = require("child_process");

const PORT = Number(process.env.PORT) || 5000;
const ROOT_DIR = path.resolve(__dirname, "../..");
const PREDICT_SCRIPT = path.join(ROOT_DIR, "ml", "predict.py");
const UPLOAD_DIR = path.resolve(__dirname, "../uploads");

// Prefer the project's virtual environment so the right packages are used.
function findPython() {
  if (process.env.PYTHON) return process.env.PYTHON;
  const candidates = [
    path.join(ROOT_DIR, ".venv", "Scripts", "python.exe"), // Windows
    path.join(ROOT_DIR, ".venv", "bin", "python"), // macOS / Linux
  ];
  return (
    candidates.find((p) => fs.existsSync(p)) ??
    (process.platform === "win32" ? "python" : "python3")
  );
}
const PYTHON = findPython();

fs.mkdirSync(UPLOAD_DIR, { recursive: true });

const upload = multer({
  storage: multer.diskStorage({
    destination: UPLOAD_DIR,
    filename: (_req, file, cb) => {
      const extension = path.extname(file.originalname) || ".jpg";
      cb(null, `${Date.now()}-${Math.round(Math.random() * 1e9)}${extension}`);
    },
  }),
  limits: { fileSize: 10 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => cb(null, file.mimetype.startsWith("image/")),
});

const app = express();

app.use(
  cors({
    origin: [/^http:\/\/localhost:\d+$/, /^http:\/\/127\.0\.0\.1:\d+$/],
  })
);

function runPrediction(imagePath) {
  return new Promise((resolve, reject) => {
    const python = spawn(PYTHON, [PREDICT_SCRIPT, imagePath], {
      cwd: path.dirname(PREDICT_SCRIPT),
    });

    let output = "";
    let error = "";
    python.stdout.on("data", (data) => (output += data.toString()));
    python.stderr.on("data", (data) => (error += data.toString()));

    python.on("error", reject); // e.g. Python executable not found
    python.on("close", (code) => {
      if (code !== 0) {
        return reject(new Error(`predict.py exited with ${code}\n${error}`));
      }
      try {
        // predict.py prints exactly one JSON line as its final output.
        const lines = output.trim().split(/\r?\n/);
        resolve(JSON.parse(lines[lines.length - 1]));
      } catch {
        reject(new Error(`Invalid predict.py output: ${output}`));
      }
    });
  });
}

app.post("/predict", upload.single("image"), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({
      success: false,
      message: "No image uploaded.",
    });
  }

  try {
    const result = await runPrediction(req.file.path);
    res.json(result);
  } catch (err) {
    console.error(err.message);
    res.status(500).json({ success: false, message: "Prediction failed." });
  } finally {
    fs.unlink(req.file.path, (err) => {
      if (err) console.error("Failed to delete uploaded file:", err.message);
    });
  }
});

app.get("/health", (_req, res) => res.json({ status: "ok" }));

// Multer errors (e.g. file too large) and anything else unexpected
app.use((err, _req, res, _next) => {
  console.error(err.message);
  res.status(400).json({ success: false, message: err.message });
});

app.listen(PORT, () => {
  console.log(`Server running on http://localhost:${PORT}`);
  console.log(`Using Python: ${PYTHON}`);
});

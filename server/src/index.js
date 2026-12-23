// The web server. It has one route, POST /predict, which receives a captured
// webcam frame and returns the letter predicted by the Python worker.
const express = require("express");
const multer = require("multer");
const path = require("path");
const cors = require("cors");
const fs = require("fs");
const predictor = require("./predictor");

const PORT = 5000;
const ALLOWED_ORIGINS = ["http://localhost:5173"]; // the Vite client
const NUM_LANDMARKS = 21;

const app = express();

// Only let the client's own pages call this server. Requests without an
// origin (e.g. from curl) are allowed too.
app.use(
  cors({
    origin: (origin, callback) => {
      if (!origin || ALLOWED_ORIGINS.includes(origin)) {
        callback(null, true);
      } else {
        callback(new Error("Not allowed by CORS!"));
      }
    },
    optionsSuccessStatus: 200,
    credentials: true,
  })
);

// Uploaded frames are saved under a timestamp name and deleted after use.
const upload = multer({
  storage: multer.diskStorage({
    destination: "./uploads/",
    filename: (_req, file, callback) => {
      const extension = path.extname(file.originalname);
      callback(null, `${Date.now()}${extension}`);
    },
  }),
});

function isPoint(value) {
  return (
    Array.isArray(value) && value.length === 2 && value.every(Number.isFinite)
  );
}

// Expects JSON [[x, y], ...] with 21 finite pixel coordinates; anything else
// is ignored so bad landmarks can never break a prediction.
function parseLandmarks(text) {
  if (typeof text !== "string") return null;
  try {
    const points = JSON.parse(text);
    const isValid =
      Array.isArray(points) &&
      points.length === NUM_LANDMARKS &&
      points.every(isPoint);
    return isValid ? points : null;
  } catch {
    return null;
  }
}

function deleteUpload(filePath) {
  fs.unlink(filePath, (err) => {
    if (err) {
      console.error("Failed to delete uploaded file:", err);
    }
  });
}

app.post("/predict", upload.single("image"), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({
      success: false,
      message: "No image uploaded",
    });
  }

  // The browser's live-tracked landmarks for this frame. When present they are
  // used for the prediction; otherwise the hand is detected in the image.
  const landmarks = parseLandmarks(req.body?.landmarks);

  try {
    const result = await predictor.predict(req.file.path, landmarks);
    return res.json(result);
  } catch (err) {
    console.error("Prediction failed:", err.message);
    return res.status(500).json({
      success: false,
      message: "Prediction failed",
    });
  } finally {
    deleteUpload(req.file.path);
  }
});

app.listen(PORT, () => {
  console.log(`Server running on http://localhost:${PORT}`);
  predictor.start(); // load the model now, not on the first capture
});

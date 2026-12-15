const express = require("express");
const multer = require("multer");
const path = require("path");
const cors = require("cors");
const fs = require("fs");
const predictor = require("./predictor");

const app = express();
const allowedOrigins = ["http://localhost:5173"]
const corsOptions = {
  origin: (origin, callback) => {
    if (!origin || allowedOrigins.includes(origin)) {
      callback(null, true);
    } else {
      callback(new Error("Not allowed by CORS!"));
    }
  },
  optionsSuccessStatus: 200,
  credentials: true,        
};

const storage = multer.diskStorage({
  destination: "./uploads/",
  filename: (_req, file, cb) => {
    const extension = path.extname(file.originalname);
    cb(null, `${Date.now()}${extension}`);
  }
});

const upload = multer({
  storage
});

app.use(cors(corsOptions))

// Expect JSON [[x, y], ...] with 21 finite pixel coordinates; anything else
// is ignored so a bad hint can never break a prediction.
function parseLandmarks(text) {
  if (typeof text !== "string") return null;
  try {
    const points = JSON.parse(text);
    const valid =
      Array.isArray(points) &&
      points.length === 21 &&
      points.every(
        (p) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite)
      );
    return valid ? points : null;
  } catch {
    return null;
  }
}

app.post("/predict", upload.single("image"), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({
      success: false,
      message: "No image uploaded"
    });
  }

  // The browser's live-tracked landmarks for this frame. When present they are
  // used for the prediction; otherwise the hand is detected in the image.
  const hint = parseLandmarks(req.body?.landmarks);

  try {
    const result = await predictor.predict(req.file.path, hint);
    return res.json(result);
  } catch (err) {
    console.error("Prediction failed:", err.message);
    return res.status(500).json({
      success: false,
      message: "Prediction failed"
    });
  } finally {
    fs.unlink(req.file.path, (err) => {
      if (err) {
        console.error("Failed to delete uploaded file:", err);
      }
    });
  }
});

const PORT = 5000;

app.listen(PORT, () => {
  console.log(`Server running on http://localhost:${PORT}`);
  predictor.start(); // load the model now, not on the first capture
});
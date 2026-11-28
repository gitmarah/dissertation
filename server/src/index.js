const express = require("express");
const multer = require("multer");
const path = require("path");
const cors = require("cors");
const fs = require("fs");
const { spawn } = require("child_process");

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

app.post("/predict", upload.single("image"), (req, res) => {
  if (!req.file) {
    return res.status(400).json({
      success: false,
      message: "No image uploaded"
    });
  }

  let output = "";
  let error = "";

  
  const python = spawn("python", [
    path.join(__dirname, "..", "..", "ml", "predict.py"),
    req.file.path,
  ]);

  python.stdout.on("data", (data) => {
    output += data.toString();
  });

  python.stderr.on("data", (data) => {
    error += data.toString();
  });

  python.on("close", (code) => {
    fs.unlink(req.file.path, (err) => {
      if (err) {
        console.error("Failed to delete uploaded file:", err);
      }
    });
  
    if (code !== 0) {
      console.error(error);
  
      return res.status(500).json({
        success: false,
        message: "Prediction failed"
      });
    }
  
    try {
      const result = JSON.parse(output);
  
      return res.json(result);
    } catch (err) {
      console.error("Invalid Python response:", output);
  
      return res.status(500).json({
        success: false,
        message: "Invalid prediction response"
      });
    }
  });
});

const PORT = 5000;

app.listen(PORT, () => {
  console.log(`Server running on http://localhost:${PORT}`);
});
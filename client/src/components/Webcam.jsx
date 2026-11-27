import { useEffect, useRef, useState } from "react";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";

const PREDICT_URL =
  import.meta.env.VITE_PREDICT_URL ?? "http://localhost:5000/predict";

// Served locally (copied by scripts/copy-mediapipe.js) so no internet is needed
const WASM_URL = "/mediapipe/wasm";
const MODEL_URL = "/mediapipe/hand_landmarker.task";

/* ---------- Camera ---------- */

function useWebcam() {
  const videoRef = useRef(null);
  const [isReady, setIsReady] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    let cancelled = false;
    let stream;

    (async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user" },
          audio: false,
        });

        // Cleanup already ran (e.g. StrictMode): release the camera right away
        if (cancelled) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }

        videoRef.current.srcObject = stream;
      } catch (err) {
        console.error(err);
        if (!cancelled) setError("Unable to access your webcam.");
      }
    })();

    return () => {
      cancelled = true;
      stream?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  return {
    videoRef,
    isReady,
    error,
    onLoadedMetadata: () => setIsReady(true),
  };
}

/* ---------- Hand skeleton ---------- */

const FINGERTIPS = new Set([4, 8, 12, 16, 20]);

function drawSkeleton(canvas, video, landmarks) {
  const dpr = window.devicePixelRatio || 1;
  const cw = canvas.clientWidth;
  const ch = canvas.clientHeight;

  // Only resize when needed: setting width/height clears the canvas
  if (canvas.width !== cw * dpr || canvas.height !== ch * dpr) {
    canvas.width = cw * dpr;
    canvas.height = ch * dpr;
  }

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);
  if (!landmarks) return;

  // Map normalized landmarks to screen pixels, accounting for object-cover
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const scale = Math.max(cw / vw, ch / vh);
  const offsetX = (cw - vw * scale) / 2;
  const offsetY = (ch - vh * scale) / 2;
  const pts = landmarks.map((p) => ({
    x: p.x * vw * scale + offsetX,
    y: p.y * vh * scale + offsetY,
  }));

  // Bones
  ctx.lineWidth = 3;
  ctx.lineCap = "round";
  ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
  ctx.beginPath();
  for (const { start, end } of HandLandmarker.HAND_CONNECTIONS) {
    ctx.moveTo(pts[start].x, pts[start].y);
    ctx.lineTo(pts[end].x, pts[end].y);
  }
  ctx.stroke();

  // Joints
  pts.forEach((p, i) => {
    ctx.beginPath();
    ctx.arc(p.x, p.y, FINGERTIPS.has(i) ? 6 : 4, 0, Math.PI * 2);
    ctx.fillStyle = FINGERTIPS.has(i) ? "#3b82f6" : "#ffffff";
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "rgba(0, 0, 0, 0.5)";
    ctx.stroke();
  });
}

/**
 * Runs hand tracking on the live video and draws the skeleton on the canvas.
 * While `paused` is true the loop stops, so the last skeleton stays on screen
 * over the frozen capture.
 */
function useHandSkeleton(videoRef, canvasRef, paused) {
  const pausedRef = useRef(paused);

  useEffect(() => {
    pausedRef.current = paused;
  }, [paused]);

  useEffect(() => {
    let cancelled = false;
    let rafId;
    let landmarker;
    let lastVideoTime = -1;

    const loop = () => {
      rafId = requestAnimationFrame(loop);
      if (pausedRef.current) return;

      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (!video || !canvas || video.readyState < 2) return;
      if (video.currentTime === lastVideoTime) return; // no new frame yet
      lastVideoTime = video.currentTime;

      const result = landmarker.detectForVideo(video, performance.now());
      drawSkeleton(canvas, video, result.landmarks[0]);
    };

    (async () => {
      try {
        const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
        const create = (delegate) =>
          HandLandmarker.createFromOptions(fileset, {
            baseOptions: { modelAssetPath: MODEL_URL, delegate },
            runningMode: "VIDEO",
            numHands: 1,
          });
        // Fall back to CPU on machines without WebGL/GPU support
        landmarker = await create("GPU").catch(() => create("CPU"));

        if (cancelled) {
          landmarker.close();
          return;
        }
        loop();
      } catch (err) {
        console.error("Hand tracking failed to start:", err);
      }
    })();

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      landmarker?.close();
    };
  }, [videoRef, canvasRef]);
}

/* ---------- Helpers ---------- */

function captureFrame(video) {
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);

  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) =>
        blob ? resolve(blob) : reject(new Error("Failed to encode image")),
      "image/jpeg",
      0.9
    );
  });
}

async function predictLetter(blob, signal) {
  const formData = new FormData();
  formData.append("image", blob, "capture.jpg");

  const response = await fetch(PREDICT_URL, {
    method: "POST",
    body: formData,
    signal,
  });

  if (!response.ok) {
    throw new Error(`Server responded with ${response.status}`);
  }

  return response.json();
}

/* ---------- UI ---------- */

function PredictionResult({ prediction, confidence }) {
  return (
    <div className="mx-auto w-fit min-w-48 rounded-2xl bg-black/60 px-8 py-4 text-center text-white shadow-lg backdrop-blur-md">
      <p className="text-sm text-white/70">Predicted letter</p>
      <p className="text-7xl font-bold leading-none">
        {prediction.toUpperCase()}
      </p>
      <p className="mt-2 text-sm text-white/80">
        Confidence: {Math.round(confidence * 100)}%
      </p>
    </div>
  );
}

function Webcam() {
  const { videoRef, isReady, error, onLoadedMetadata } = useWebcam();
  const skeletonRef = useRef(null);

  const [capturedUrl, setCapturedUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [predictionError, setPredictionError] = useState(null);
  const [loading, setLoading] = useState(false);

  const abortRef = useRef(null);

  useHandSkeleton(videoRef, skeletonRef, !!capturedUrl);

  // Revoke the object URL when it's replaced or the component unmounts
  useEffect(() => {
    if (!capturedUrl) return;
    return () => URL.revokeObjectURL(capturedUrl);
  }, [capturedUrl]);

  // Cancel any in-flight request on unmount
  useEffect(() => () => abortRef.current?.abort(), []);

  const reset = () => {
    abortRef.current?.abort();
    setCapturedUrl(null);
    setResult(null);
    setPredictionError(null);
    setLoading(false);
  };

  const handleCapture = async () => {
    const controller = new AbortController();
    abortRef.current = controller;

    setResult(null);
    setPredictionError(null);
    setLoading(true);

    try {
      const blob = await captureFrame(videoRef.current);
      setCapturedUrl(URL.createObjectURL(blob));

      const data = await predictLetter(blob, controller.signal);

      if (!data.success) {
        setPredictionError(data.message ?? "Couldn't recognize the sign.");
        return;
      }

      setResult(data);
    } catch (err) {
      if (err.name === "AbortError") return;
      console.error("Prediction failed:", err);
      setPredictionError("Unable to get prediction.");
    } finally {
      setLoading(false);
    }
  };

  if (error) {
    return (
      <div
        role="alert"
        className="flex h-dvh w-screen items-center justify-center bg-black p-6 text-center text-white"
      >
        {error}
      </div>
    );
  }

  return (
    <div className="relative h-dvh w-screen overflow-hidden bg-black">
      {/* Keep the video mounted so the stream stays attached after "Redo" */}
      <video
        ref={videoRef}
        onLoadedMetadata={onLoadedMetadata}
        autoPlay
        playsInline
        muted
        className={`absolute inset-0 h-full w-full object-cover ${
          capturedUrl ? "hidden" : ""
        }`}
      />

      {capturedUrl && (
        <img
          src={capturedUrl}
          alt="Captured hand"
          className="absolute inset-0 h-full w-full object-cover"
        />
      )}

      {/* Hand skeleton */}
      <canvas
        ref={skeletonRef}
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 h-full w-full"
      />

      {/* Top overlay: errors */}
      <div
        aria-live="polite"
        className="absolute inset-x-0 top-0 p-4 pt-[max(1rem,env(safe-area-inset-top))]"
      >
        {predictionError && (
          <div className="mx-auto max-w-md rounded-xl bg-red-600/90 p-4 text-center text-white shadow-lg backdrop-blur-md">
            {predictionError}
          </div>
        )}
      </div>

      {/* Bottom overlay: result + button */}
      <div className="absolute inset-x-0 bottom-0 space-y-4 bg-gradient-to-t from-black/60 to-transparent p-4 pb-[max(1rem,env(safe-area-inset-bottom))] pt-16">
        <div aria-live="polite">
          {result && <PredictionResult {...result} />}
        </div>

        <button
          onClick={capturedUrl ? reset : handleCapture}
          disabled={(loading && !capturedUrl) || !isReady}
          className="mx-auto block w-full max-w-md rounded-full bg-blue-600 px-6 py-4 font-semibold text-white shadow-lg disabled:opacity-50"
        >
          {loading
            ? "Recognizing..."
            : capturedUrl
            ? "Redo"
            : "Capture & Recognize"}
        </button>
      </div>
    </div>
  );
}

export default Webcam;
import { useEffect, useRef, useState } from "react";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import { Link } from "react-router-dom";

const PREDICT_URL =
  import.meta.env.VITE_PREDICT_URL ?? "http://localhost:5000/predict";
const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.0/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";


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


const FINGERTIPS = new Set([4, 8, 12, 16, 20]);

function drawSkeleton(canvas, video, landmarks) {
  const dpr = window.devicePixelRatio || 1;
  const cw = canvas.clientWidth;
  const ch = canvas.clientHeight;


  if (canvas.width !== cw * dpr || canvas.height !== ch * dpr) {
    canvas.width = cw * dpr;
    canvas.height = ch * dpr;
  }

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);
  if (!landmarks) return;


  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const scale = Math.max(cw / vw, ch / vh);
  const offsetX = (cw - vw * scale) / 2;
  const offsetY = (ch - vh * scale) / 2;
  const pts = landmarks.map((p) => ({
    x: p.x * vw * scale + offsetX,
    y: p.y * vh * scale + offsetY,
  }));


  ctx.lineWidth = 3;
  ctx.lineCap = "round";
  ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
  ctx.beginPath();
  for (const { start, end } of HandLandmarker.HAND_CONNECTIONS) {
    ctx.moveTo(pts[start].x, pts[start].y);
    ctx.lineTo(pts[end].x, pts[end].y);
  }
  ctx.stroke();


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


// Returns a ref holding the latest tracked hand: { landmarks, videoTime },
// where landmarks is MediaPipe's normalised 21 points or null (no hand).
function useHandSkeleton(videoRef, canvasRef, paused) {
  const pausedRef = useRef(paused);
  const latestRef = useRef({ landmarks: null, videoTime: -1 });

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
      latestRef.current = {
        landmarks: result.landmarks[0] ?? null,
        videoTime: video.currentTime,
      };
      drawSkeleton(canvas, video, result.landmarks[0]);
    };

    (async () => {
      try {
        const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
        landmarker = await HandLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
          runningMode: "VIDEO",
          numHands: 1,
        });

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

  return latestRef;
}

// The tracked landmarks for the frame being captured, as [[x, y], ...] in
// pixels of the captured image, or null. Landmarks older than MAX_HINT_AGE
// seconds of video belong to a different frame and are not sent.
const MAX_HINT_AGE = 0.1;

function landmarksForCapture(video, latest) {
  const { landmarks, videoTime } = latest;
  if (!landmarks) return null;
  if (Math.abs(video.currentTime - videoTime) > MAX_HINT_AGE) return null;
  return landmarks.map((p) => [p.x * video.videoWidth, p.y * video.videoHeight]);
}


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

async function predictLetter(blob, landmarks, signal) {
  const formData = new FormData();
  if (landmarks) {
    formData.append("landmarks", JSON.stringify(landmarks));
  }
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

  const trackedHandRef = useHandSkeleton(videoRef, skeletonRef, !!capturedUrl);

  useEffect(() => {
    if (!capturedUrl) return;
    return () => URL.revokeObjectURL(capturedUrl);
  }, [capturedUrl]);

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
      // Read the tracked landmarks before the (async) encode, while they
      // still match the frame being captured.
      const landmarks = landmarksForCapture(
        videoRef.current,
        trackedHandRef.current
      );
      const blob = await captureFrame(videoRef.current);
      setCapturedUrl(URL.createObjectURL(blob));

      const data = await predictLetter(blob, landmarks, controller.signal);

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

      <canvas
        ref={skeletonRef}
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 h-full w-full"
      />

      <Link
        to="/"
        aria-label="Back to home"
        className="absolute left-4 top-4 z-10 flex h-10 px-2 text-white items-center justify-center rounded-full bg-black/50 hover:bg-black/70"
      >
        Back
      </Link>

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

      <div className="absolute inset-x-0 bottom-0 space-y-4 bg-linear-to-t from-black/60 to-transparent p-4 pb-[max(1rem,env(safe-area-inset-bottom))] pt-16">
        <div aria-live="polite">
          {result && <PredictionResult {...result} />}
        </div>

        <button
          onClick={capturedUrl ? reset : handleCapture}
          disabled={(loading && !capturedUrl) || !isReady}
          className="mx-auto block w-full max-w-md rounded-full bg-blue-600 px-6 py-4 font-semibold text-white shadow-lg disabled:opacity-50 cursor-pointer"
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
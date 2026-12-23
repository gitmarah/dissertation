// The webcam page. It works in this order:
//   1. useWebcam shows the live camera picture.
//   2. useHandSkeleton tracks the hand in it and draws its skeleton on top.
//   3. On "Capture & Recognize", the current frame and the tracked landmarks
//      are sent to the server, and the predicted letter is shown.
import { useEffect, useRef, useState } from "react";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import { Link } from "react-router-dom";

const PREDICT_URL =
  import.meta.env.VITE_PREDICT_URL ?? "http://localhost:5000/predict";
const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.0/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

// Tracked landmarks older than this (in seconds of video) belong to a
// different frame from the captured one, and are not sent.
const MAX_LANDMARK_AGE = 0.1;

const FINGERTIPS = new Set([4, 8, 12, 16, 20]); // MediaPipe landmark numbers


// ---------------------------------------------------------------- camera

function stopCamera(stream) {
  stream?.getTracks().forEach((track) => track.stop());
}

// Opens the webcam and shows it in the <video> element given videoRef.
function useWebcam() {
  const videoRef = useRef(null);
  const [isReady, setIsReady] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    let cancelled = false; // true once the user has left the page
    let stream;

    (async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user" },
          audio: false,
        });

        if (cancelled) {
          stopCamera(stream);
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
      stopCamera(stream);
    };
  }, []);

  return {
    videoRef,
    isReady,
    error,
    onLoadedMetadata: () => setIsReady(true),
  };
}


// --------------------------------------------------------- hand tracking

// Matches the canvas resolution to its size on screen, so lines stay sharp on
// high-density displays, and clears it. Returns the drawing context.
function prepareCanvas(canvas) {
  const pixelRatio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;

  if (
    canvas.width !== width * pixelRatio ||
    canvas.height !== height * pixelRatio
  ) {
    canvas.width = width * pixelRatio;
    canvas.height = height * pixelRatio;
  }

  const context = canvas.getContext("2d");
  context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  context.clearRect(0, 0, width, height);
  return context;
}

// Converts landmarks (fractions of the video frame) to canvas positions. The
// video fills the page with "object-cover", which enlarges it and cuts off
// the overflow, so the same scale and offset are applied here.
function toCanvasPoints(landmarks, canvas, video) {
  const { clientWidth, clientHeight } = canvas;
  const { videoWidth, videoHeight } = video;
  const scale = Math.max(clientWidth / videoWidth, clientHeight / videoHeight);
  const offsetX = (clientWidth - videoWidth * scale) / 2;
  const offsetY = (clientHeight - videoHeight * scale) / 2;

  return landmarks.map((landmark) => ({
    x: landmark.x * videoWidth * scale + offsetX,
    y: landmark.y * videoHeight * scale + offsetY,
  }));
}

function drawBones(context, points) {
  context.lineWidth = 3;
  context.lineCap = "round";
  context.strokeStyle = "rgba(255, 255, 255, 0.85)";
  context.beginPath();
  for (const { start, end } of HandLandmarker.HAND_CONNECTIONS) {
    context.moveTo(points[start].x, points[start].y);
    context.lineTo(points[end].x, points[end].y);
  }
  context.stroke();
}

// Fingertips are drawn larger and in blue.
function drawJoints(context, points) {
  points.forEach((point, index) => {
    const isFingertip = FINGERTIPS.has(index);
    context.beginPath();
    context.arc(point.x, point.y, isFingertip ? 6 : 4, 0, Math.PI * 2);
    context.fillStyle = isFingertip ? "#3b82f6" : "#ffffff";
    context.fill();
    context.lineWidth = 1.5;
    context.strokeStyle = "rgba(0, 0, 0, 0.5)";
    context.stroke();
  });
}

// Draws the hand over the video, or just clears the canvas if there is none.
function drawSkeleton(canvas, video, landmarks) {
  const context = prepareCanvas(canvas);
  if (!landmarks) return;

  const points = toCanvasPoints(landmarks, canvas, video);
  drawBones(context, points);
  drawJoints(context, points);
}

// Tracks the hand in every new video frame until `paused` is true.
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
    let animationFrameId;
    let landmarker;
    let lastVideoTime = -1;

    const trackNextFrame = () => {
      animationFrameId = requestAnimationFrame(trackNextFrame);
      if (pausedRef.current) return;

      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (!video || !canvas || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
        return;
      }
      if (video.currentTime === lastVideoTime) return; // no new frame yet
      lastVideoTime = video.currentTime;

      const result = landmarker.detectForVideo(video, performance.now());
      const landmarks = result.landmarks[0] ?? null;
      latestRef.current = { landmarks, videoTime: video.currentTime };
      drawSkeleton(canvas, video, landmarks);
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
        trackNextFrame();
      } catch (err) {
        console.error("Hand tracking failed to start:", err);
      }
    })();

    return () => {
      cancelled = true;
      cancelAnimationFrame(animationFrameId);
      landmarker?.close();
    };
  }, [videoRef, canvasRef]);

  return latestRef;
}


// ------------------------------------------------- capture and prediction

// The tracked landmarks for the frame being captured, as [[x, y], ...] in
// pixels of the captured image, or null if there are none recent enough.
function landmarksForCapture(video, trackedHand) {
  const { landmarks, videoTime } = trackedHand;
  if (!landmarks) return null;
  if (Math.abs(video.currentTime - videoTime) > MAX_LANDMARK_AGE) return null;
  return landmarks.map((landmark) => [
    landmark.x * video.videoWidth,
    landmark.y * video.videoHeight,
  ]);
}

// Takes a still picture of the video, as a JPEG.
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

// Sends the picture and landmarks to the server and returns its answer.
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


// ------------------------------------------------------------------ page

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

  // The captured picture; null while the live video is showing
  const [capturedUrl, setCapturedUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [predictionError, setPredictionError] = useState(null);
  const [loading, setLoading] = useState(false);

  const abortRef = useRef(null); // cancels the request being sent

  const isPaused = Boolean(capturedUrl);
  const trackedHandRef = useHandSkeleton(videoRef, skeletonRef, isPaused);

  // Free the captured picture's memory when it is replaced
  useEffect(() => {
    if (!capturedUrl) return;
    return () => URL.revokeObjectURL(capturedUrl);
  }, [capturedUrl]);

  // Cancel any request still running when the user leaves the page
  useEffect(() => () => abortRef.current?.abort(), []);

  // Goes back to the live video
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
      if (err.name === "AbortError") return; // cancelled by the user
      console.error("Prediction failed:", err);
      setPredictionError("Unable to get prediction.");
    } finally {
      setLoading(false);
    }
  };

  let buttonLabel = "Capture & Recognize";
  if (loading) {
    buttonLabel = "Recognizing...";
  } else if (capturedUrl) {
    buttonLabel = "Redo";
  }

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
          {buttonLabel}
        </button>
      </div>
    </div>
  );
}

export default Webcam;

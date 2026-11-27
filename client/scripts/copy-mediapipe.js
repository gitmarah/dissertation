// Copies the MediaPipe WASM runtime (from the installed npm package) and the
// hand landmark model (from ../ml) into public/mediapipe so the prototype's
// live hand skeleton works without an internet connection.
// Runs automatically before `npm run dev` and `npm run build`.

import { cpSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const clientDir = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const target = resolve(clientDir, "public", "mediapipe");

mkdirSync(target, { recursive: true });
cpSync(
  resolve(clientDir, "node_modules", "@mediapipe", "tasks-vision", "wasm"),
  resolve(target, "wasm"),
  { recursive: true }
);
cpSync(
  resolve(clientDir, "..", "ml", "hand_landmarker.task"),
  resolve(target, "hand_landmarker.task")
);

console.log("MediaPipe assets copied to public/mediapipe");

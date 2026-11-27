# Static ASL Letter Recognition: MediaPipe Landmarks + Random Forest

Code for the dissertation (see `Documentation.pdf`). The project recognises the 24 static
ASL alphabet letters (J and Z excluded) from a single webcam image. It uses MediaPipe hand
landmarks and a Random Forest classifier, and runs on a CPU without an internet connection.

```
ml/
  landmarks.py            MediaPipe extraction + wrist-relative, max-distance normalisation (42 features)
  main.py                 Stage 1: asl_dataset/ images -> dataset.csv, image_mapping.csv, failed-dataset.csv
  train.ipynb             Stage 2: split, baseline, CV, grid search, evaluation, permutation importance,
                          42 vs 77 features, figures (figures/), saves asl_random_forest.pkl
  predict.py              Inference on one image -> {"success", "prediction", "confidence"}
  hand_landmarker.task    MediaPipe Hand Landmarker model
  asl_random_forest.pkl   Trained (tuned) model used by the prototype
server/                   Node.js + Express: POST /predict -> runs ml/predict.py, deletes the upload
client/                   React + Vite: webcam capture, live hand skeleton, shows letter + confidence
```

## 1. Python setup (Python 3.11 or 3.12)

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Reproduce the pipeline (optional; the outputs are already committed)

Download the *American Sign Language Dataset* from Kaggle (2,515 images) and place the
letter folders under `ml/asl_dataset/` (`ml/asl_dataset/a`, `ml/asl_dataset/b`, ...).

```bash
python ml/main.py               # 1,119 valid samples, 556 with no hand detected
cd ml && jupyter execute train.ipynb   # or open it in VS Code and Run All
```

The notebook reproduces Chapter 4: baseline 96.88%, all-data CV mean 0.9473, best CV
0.9296, tuned test accuracy 97.77%, and 77-feature accuracy 96.88%.

## 3. Run the prototype

Requires Node.js 20+. Use two terminals:

```bash
cd server && npm install && npm start      # http://localhost:5000
cd client && npm install && npm run dev    # http://localhost:5173
```

Open http://localhost:5173, allow camera access, sign a letter and press **Capture & Recognize**.

The server uses `.venv` automatically when it exists. To use a different interpreter,
set the `PYTHON` environment variable. To point the client at another server, set `VITE_PREDICT_URL`.

The prototype classifies one captured frame per request. The confidence shown is the
forest's mean class probability, not a calibrated probability. It is a practice-feedback
proof of concept, not a sign language translator.

"""Long-running prediction process used by the server.

Starting Python and importing MediaPipe and PyTorch takes several
seconds, far longer than a prediction. The server therefore starts this script
once and keeps it running, instead of running predict.py for every capture.

Protocol: one JSON object per line.
  stdin:  {"id": 1, "image": "path/to/frame.jpg",
           "landmarks": [[x, y], ...] or null}
  stdout: {"ready": true}                       once, after loading
          {"id": 1, "result": {...}}            predict.py's result
          {"id": 1, "error": "..."}             if the prediction raised
The script exits when stdin closes, i.e. when the server stops.
"""
import json
import os
import sys
from pathlib import Path

# Keep stdout for the protocol only: anything else written to it (by Python
# libraries or MediaPipe's native code) is sent to stderr instead.
# File descriptor 1 is stdout and 2 is stderr.
protocol = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)
sys.stdout = sys.stderr

# Make the ml/ folder importable when this file is run directly as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Imported after the redirect, so anything printed while loading goes to stderr
from inference.predict import predict_image, validate_landmarks  # noqa: E402


def send(message):
    """Send one JSON message to the server straight away."""
    protocol.write(json.dumps(message) + "\n")
    protocol.flush()


def handle(line):
    """Answer one request line; lines that are not JSON are ignored."""
    try:
        request = json.loads(line)
    except ValueError:
        return
    request_id = request.get("id")
    try:
        landmarks = request.get("landmarks")
        if landmarks is not None:
            landmarks = validate_landmarks(landmarks)
        result = predict_image(request["image"], landmarks)
        send({"id": request_id, "result": result})
    except Exception as error:  # report it and keep serving
        send({"id": request_id, "error": f"{type(error).__name__}: {error}"})


def main():
    send({"ready": True})
    for line in sys.stdin:
        if line.strip():
            handle(line)


if __name__ == "__main__":
    main()

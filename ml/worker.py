"""Long-running prediction process used by the server.

Starting Python and importing MediaPipe, scikit-learn and pandas takes several
seconds, far longer than a prediction. The server therefore starts this script
once and keeps it running, instead of running predict.py for every capture.

Protocol: one JSON object per line.
  stdin:  {"id": 1, "image": "path/to/frame.jpg", "hint": [[x, y], ...] or null}
  stdout: {"ready": true}                       once, after loading
          {"id": 1, "result": {...}}            predict.py's result
          {"id": 1, "error": "..."}             if the prediction raised
The script exits when stdin closes, i.e. when the server stops.
"""
import os
import sys
import json

# Keep stdout for the protocol only: anything else written to it (by Python
# libraries or MediaPipe's native code) is sent to stderr instead.
protocol = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)
sys.stdout = sys.stderr

from predict import predict_image, validate_hint  # noqa: E402 (after redirect)


def send(message):
    protocol.write(json.dumps(message) + "\n")
    protocol.flush()


def handle(line):
    try:
        request = json.loads(line)
    except ValueError:
        return
    request_id = request.get("id")
    try:
        hint = request.get("hint")
        hint = validate_hint(hint) if hint is not None else None
        send({"id": request_id, "result": predict_image(request["image"], hint)})
    except Exception as error:  # report and keep serving
        send({"id": request_id, "error": f"{type(error).__name__}: {error}"})


def main():
    send({"ready": True})
    for line in sys.stdin:
        if line.strip():
            handle(line)


if __name__ == "__main__":
    main()

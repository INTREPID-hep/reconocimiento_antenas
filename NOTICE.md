# Third-party notices

## mediapipe_jetson (xuangea2)

The application in `app/` starts from the project <https://github.com/xuangea2/mediapipe_jetson> (antenna classification demo on Jetson Orin: camera capture, MediaPipe Hands, hand+object cropping, sliding window and web server). The files of that project that this repository uses are included; the ones that are not used (Jetson installation, Jetson models and metrics, etc.) have not been included.

Original files, unmodified:
`app/main.py`, `app/services/classifier.py`, `app/services/gesture_rules.py`, `app/services/perf_logger.py`, `app/static/css/`, `app/static/images/`, `app/data/class_names.json`.

Original files, only translated to English (comments and user-visible texts; the page title in `index.html` now says Kria KV260):
`app/templates/index.html`.

Original files, modified:
`app/services/camera.py` (MJPG, 1-frame buffer, simulated camera), `app/services/config.py` (Kria and backend variables), `app/services/unified_pipeline.py` (DPU/split/FPGA backends, decoupled video, clean demo stream, classification of all hands), `app/services/web.py` (`.xmodel` model selector, capture page), `app/services/mediapipe_hands.py` (translated; discovery + tracking mode and duplicate-hand removal), `app/static/js/app.js` (translated; demo mode streams).

## Other dependencies

MediaPipe, OpenCV, FastAPI, ONNX Runtime, PyTorch/torchvision, Vitis AI / VART, hls4ml and Vitis/Vivado are used under their own licenses; they are not redistributed here.

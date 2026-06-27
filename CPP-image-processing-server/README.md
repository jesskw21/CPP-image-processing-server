# Real-Time Face Detection Server

A high-performance, multithreaded C++ server that captures live video (webcam or RTSP stream), runs Haar-cascade face detection on every frame, and streams JSON detection results to TCP clients over a local network — all with minimal latency and zero heap allocation in the hot path.

## Architecture

```
[Camera / RTSP]
      │
      ▼
 RtspCapture          ← dedicated capture thread
 (cv::VideoCapture)
      │  PooledBuffer (RAII, zero-copy cv::Mat header)
      ▼
  FrameQueue           ← bounded lock-free-style queue (mutex + condvar)
      │
      ▼
 FrameProcessor        ← detection thread
 (Haar cascade)        grayscale → equalizeHist → detectMultiScale
      │  DetectionResult {timestamp, faces[], fps}
      ▼
  TcpServer            ← Boost.Asio async I/O thread
  (async_accept)       broadcasts newline-delimited JSON to all clients
```

### Key design decisions

| Component | Technique | Why |
|---|---|---|
| `MemoryPool` | Fixed-size pre-allocated block pool | Eliminates malloc/free in the capture hot path; all blocks pre-allocated once at startup |
| `PooledBuffer` | RAII + move semantics | Block returns to pool automatically on scope exit; no manual `release()` needed, no leaks |
| `FrameQueue` | Bounded (8-slot) drop-oldest | Prevents unbounded memory growth if detection lags behind capture |
| `FrameProcessor` | `equalizeHist` before cascade | Improves detection accuracy under variable lighting |
| `TcpServer` | `boost::asio::async_write` | Non-blocking writes; slow clients never block the detection thread |

## Requirements

- macOS or Linux
- CMake ≥ 3.16
- OpenCV 4.x (`brew install opencv`)
- Boost 1.74+ (`brew install boost`)
- C++17 compiler

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc || sysctl -n hw.logicalcpu)
```

The binary is at `build/face_server`.

## Run

```bash
./build/face_server [stream] [cascade_path] [port]
```

| Argument | Default | Description |
|---|---|---|
| `stream` | `0` | Webcam index (`0`, `1`, …) **or** an RTSP URL |
| `cascade_path` | `/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml` | Path to Haar cascade XML |
| `port` | `9000` | TCP port clients connect to |

### macOS — cascade path

```bash
CASCADE=$(find /opt/homebrew -name haarcascade_frontalface_default.xml 2>/dev/null | head -1)

# Webcam
./build/face_server 0 "$CASCADE" 9000

# RTSP stream
./build/face_server rtsp://192.168.1.10:554/live "$CASCADE" 9000
```

### Linux — cascade path

```bash
./build/face_server 0 /usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml 9000
```

## Testing face detection

### 1. Connect a TCP client

In a second terminal while the server is running:

```bash
nc localhost 9000
```

You'll see a stream of JSON lines, one per processed frame:

```json
{"timestamp":1751041234567,"fps":28,"face_count":1,"faces":[{"x":210,"y":95,"w":72,"h":72}]}
{"timestamp":1751041234601,"fps":28,"face_count":1,"faces":[{"x":212,"y":96,"w":71,"h":71}]}
```

- `face_count` is `0` when no face is in frame — move your face in/out of the webcam to confirm it toggles.
- `fps` shows live processing throughput.
- Each `faces` entry gives the bounding-box `(x, y, w, h)` in pixels.

### 2. Pretty-print with jq

```bash
nc localhost 9000 | jq .
```

### 3. Log detections to a file

```bash
nc localhost 9000 | grep '"face_count":[^0]' > detections.log
```

### 4. Python client example

```python
import socket, json

with socket.create_connection(("localhost", 9000)) as s:
    f = s.makefile()
    for line in f:
        result = json.loads(line)
        if result["face_count"] > 0:
            print(f"{result['face_count']} face(s) detected at {result['fps']} FPS")
```

## Troubleshooting

**Camera doesn't open (`Failed to open: 0`)**
- macOS: grant camera access to Terminal — System Settings → Privacy & Security → Camera → enable Terminal (or iTerm2).
- Check available cameras: `system_profiler SPCameraDataType`.

**No faces detected**
- Ensure adequate lighting and that your face fills a reasonable portion of the frame.
- Try a lower `minNeighbors` (currently `4`) in `FrameProcessor.cpp` for more sensitivity.

**Port already in use**
- Change the port argument, e.g. `./build/face_server 0 "$CASCADE" 9001`.

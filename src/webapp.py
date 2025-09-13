"""
Lightweight Flask web app to visualize pixel assignment morph live via MJPEG stream.

Endpoints:
- GET / : minimal HTML UI with form for source/target, params, and an <img> streaming the MJPEG.
- POST /start : starts a new assignment job (blocking until cost+assignment computed), then redirects to /. The stream uses the latest job.
- GET /stream : MJPEG stream of frames produced by the generator.

Notes:
- For large images, downsample using size (default 192) to keep it interactive.
- Uses the same cost and assignment logic from tool.py.
"""
from __future__ import annotations
import io
import threading
from typing import Optional
from flask import Flask, Response, request, redirect, url_for, render_template_string
import cv2
import numpy as np
from PIL import Image

from .tool import load_image, resize_to_working, build_cost_matrix, solve_assignment, generate_frames, compute_preview_perm


app = Flask(__name__)


HTML = """
<!doctype html>
<title>Pixel Assignment Morph</title>
<style>
  body { font-family: system-ui, Arial, sans-serif; margin: 24px; }
  form { margin-bottom: 16px; display: grid; grid-template-columns: 140px 1fr; gap: 8px 12px; align-items: center; }
  label { font-weight: 600; }
  input, select { padding: 6px 8px; }
  .row { grid-column: 1 / -1; }
  .preview { display: flex; gap: 24px; align-items: flex-start; }
  img { border: 1px solid #ccc; background: #111; }
    .hint { color: #666; font-size: 0.9em; }
</style>
<h1>Pixel Assignment Morph (Live)</h1>
<form method="post" action="/start">
  <label>Source image</label>
  <input type="text" name="source" placeholder="C:\\path\\to\\source.jpg" required>
  <label>Target image</label>
  <input type="text" name="target" placeholder="C:\\path\\to\\target.jpg" required>
  <label>Size</label>
  <input type="number" name="size" value="192" min="32" max="512">
  <label>Frames</label>
  <input type="number" name="frames" value="120" min="10" max="600">
  <label>FPS</label>
  <input type="number" name="fps" value="20" min="1" max="60">
  <label>Cost</label>
  <select name="cost">
    <option value="color_spatial" selected>color_spatial</option>
    <option value="color">color</option>
  </select>
  <label>Alpha (spatial)</label>
  <input type="number" step="0.05" min="0" max="1" name="alpha" value="0.2">
  <label>Render stride</label>
  <input type="number" name="render_stride" value="1" min="1" max="16">
    <label>Preview mode</label>
    <select name="preview">
        <option value="on" selected>on (fast)</option>
        <option value="off">off (exact)</option>
    </select>
    <label>Final frame</label>
    <select name="final">
        <option value="source_positions" selected>source-colored at target positions</option>
        <option value="target">exact target image</option>
    </select>
  <div class="row"><button type="submit">Start</button></div>
</form>

<div class="preview">
  <div>
    <h3>Live stream</h3>
        <img src="/stream" width="512" onerror="this.src='/stream?rnd='+Math.random()" />
        <div class="hint">If the stream is black, the server might still be computing. Try smaller Size (128–192) or higher Render stride (4–8).</div>
  </div>
</div>
"""


class Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.frames_iter = None  # type: Optional[object]
        self.fps = 20
        self.computing = False
        self.last_frame = None  # type: Optional[np.ndarray]

    def set_frames(self, frames_iter, fps: int):
        with self.lock:
            self.frames_iter = frames_iter
            self.fps = fps
            self.computing = False
            self.last_frame = None

    def get_frame(self) -> Optional[np.ndarray]:
        with self.lock:
            it = self.frames_iter
            computing = self.computing
            last = self.last_frame
        if it is None:
            # If computing, return a tiny black frame; else persist last frame
            if computing:
                return np.zeros((64, 64, 3), dtype=np.uint8)
            return last
        try:
            frame = next(it)
            with self.lock:
                self.last_frame = frame
            return frame
        except StopIteration:
            # Ended; keep last None
            with self.lock:
                self.frames_iter = None
                # Keep last_frame as the final frame to persist on screen
                last = self.last_frame
            return last


JOB = Job()


@app.get("/")
def index():
    return render_template_string(HTML)


@app.post("/start")
def start():
    source = request.form.get("source")
    target = request.form.get("target")
    size = int(request.form.get("size", 192))
    frames = int(request.form.get("frames", 120))
    fps = int(request.form.get("fps", 20))
    cost = request.form.get("cost", "color_spatial")
    alpha = float(request.form.get("alpha", 0.2))
    render_stride = int(request.form.get("render_stride", 1))
    preview = request.form.get("preview", "on") == "on"
    final_mode = request.form.get("final", "source_positions")

    def compute_and_start():
        # Load & prepare images
        src = load_image(source)
        dst = load_image(target)
        src_r = resize_to_working(src, target_pixels=None, size=size)
        dst_r = resize_to_working(dst, target_pixels=None, size=size)

        # Center-crop to match
        def cc(a: np.ndarray, b: np.ndarray):
            Ha, Wa = a.shape[:2]
            Hb, Wb = b.shape[:2]
            Ht, Wt = min(Ha, Hb), min(Wa, Wb)
            def crop(img, Ht, Wt):
                h, w = img.shape[:2]
                y0 = max(0, (h - Ht) // 2)
                x0 = max(0, (w - Wt) // 2)
                return img[y0:y0+Ht, x0:x0+Wt]
            return crop(a, Ht, Wt), crop(b, Ht, Wt)

        src_w, dst_w = cc(src_r, dst_r)

        # Build assignment
        # Auto-safety: if too many pixels, force preview even if requested exact
        max_pixels = 220*220  # ~48K pixels; above this exact can stall
        force_preview = (src_w.shape[0]*src_w.shape[1] > max_pixels)
        if preview or force_preview:
            src_w, dst_w, perm = compute_preview_perm(src_w, dst_w, downsample=4, mode=cost, alpha=alpha)
        else:
            C = build_cost_matrix(src_w, dst_w, mode=cost, alpha=alpha)
            perm = solve_assignment(C)

        frames_iter = iter(
            generate_frames(
                src_w,
                dst_w,
                perm,
                frames,
                radius=None,
                render_stride=render_stride,
                final_mode=("target" if final_mode == "target" else "source_positions"),
            )
        )
        JOB.set_frames(frames_iter, fps)

    with JOB.lock:
        JOB.computing = True
        JOB.frames_iter = None

    t = threading.Thread(target=compute_and_start, daemon=True)
    t.start()

    return redirect(url_for('index'))


@app.get("/stream")
def stream():
    boundary = "frame"

    def gen():
        while True:
            frame = JOB.get_frame()
            if frame is None:
                # send a tiny black frame to keep the stream alive
                frame = np.zeros((64, 64, 3), dtype=np.uint8)
            # Encode to JPEG (guard against occasional failures)
            try:
                is_ok, buf = cv2.imencode('.jpg', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                if not is_ok:
                    continue
                jpg = buf.tobytes()
            except Exception:
                continue
            yield (b"--" + boundary.encode() + b"\r\n"
                   b"Content-Type: image/jpeg\r\n"
                   b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")

    return Response(gen(), mimetype=f"multipart/x-mixed-replace; boundary={boundary}")


def run(host="127.0.0.1", port=5000):
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    run()

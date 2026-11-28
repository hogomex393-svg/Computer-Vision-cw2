"""USB-network viewer. Python 3.8+, existing OpenCV/NumPy; no web packages."""
import argparse
import glob
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading
import time
from urllib.parse import urlparse

import cv2
import numpy as np


class Viewer:
    def __init__(self, args):
        self.args = args
        self.condition = threading.Condition()
        self.control = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.images = {}
        self.sequence = 0
        self.info = dict(state='idle', mode=None, message='选择输入后开始。摄像头失败不会自动替换为回放。',
                         frames=0, gpu_ms=None, fps=None, coverage=None, size=None)

    def status(self):
        with self.condition:
            result = dict(self.info)
        result['camera_nodes'] = sorted(glob.glob('/dev/video*'))
        result['backend'] = 'ONNX CPU 验证' if self.args.onnx else 'NX · TensorRT FP32'
        temps = {}
        for zone in Path('/sys/class/thermal').glob('thermal_zone*'):
            try:
                name = (zone / 'type').read_text().strip()
                if name in ('CPU-therm', 'GPU-therm'):
                    temps[name] = int((zone / 'temp').read_text().strip()) / 1000
            except (OSError, ValueError):
                pass
        result['temperatures'] = temps
        return result

    def update(self, **values):
        with self.condition:
            self.info.update(values)
            self.condition.notify_all()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.update(state='stopping', message='正在停止输入…')
            self.thread.join(timeout=3)
            if self.thread.is_alive():
                return False
        with self.condition:
            self.images = {}
            self.info.update(state='idle', mode=None, message='已停止。', fps=None)
            self.condition.notify_all()
        return True

    def start(self, mode):
        if mode not in ('replay', 'csi0', 'csi1', 'usb0'):
            raise ValueError('不支持的输入')
        with self.control:
            if not self.stop():
                raise RuntimeError('上一输入仍在退出，请稍后重试；不会并行启动第二个相机。')
            self.stop_event = threading.Event()
            self.update(state='starting', mode=mode, message='正在打开输入和模型…', frames=0,
                        gpu_ms=None, fps=None, coverage=None)
            self.thread = threading.Thread(target=self.run, args=(mode,), daemon=True)
            self.thread.start()

    def run(self, mode):
        capture = runner = None
        try:
            if mode != 'replay' and not glob.glob('/dev/video*'):
                raise RuntimeError('摄像头未识别：没有 /dev/video*。请先完成硬件识别；当前没有实时画面。')
            from runtime import ONNXRunner, preprocess, restore_logits, overlay, COLORS
            if mode == 'replay':
                capture = cv2.VideoCapture(str(self.args.replay))
            elif mode.startswith('csi'):
                sensor = int(mode[-1])
                pipeline = ('nvarguscamerasrc sensor-id={} ! '
                            'video/x-raw(memory:NVMM),width=1280,height=720,format=NV12,framerate=30/1 ! '
                            'nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! '
                            'video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false').format(sensor)
                capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            else:
                capture = cv2.VideoCapture(0, cv2.CAP_V4L2)
            if not capture.isOpened():
                raise RuntimeError('无法打开输入。CSI 需要驱动识别和 Argus 取流成功。')
            if self.args.onnx:
                runner = ONNXRunner(self.args.onnx)
            else:
                from nano import TensorRTRunner
                runner = TensorRTRunner(self.args.engine)
                if runner.metadata.get('smoke') or runner.metadata.get('precision') != 'fp32':
                    raise ValueError('界面只使用已交付的正式 FP32 引擎。')
            for _ in range(3):
                if self.stop_event.is_set():
                    return
                runner(np.zeros((1, 3, runner.size, runner.size), np.float32))
            started, count, average_ms = time.monotonic(), 0, None
            source_fps = capture.get(cv2.CAP_PROP_FPS)
            interval = 1 / min(15, source_fps if np.isfinite(source_fps) and source_fps > 0 else 10)
            while not self.stop_event.is_set():
                frame_start = time.monotonic()
                ok, bgr = capture.read()
                if not ok and mode == 'replay':
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, bgr = capture.read()
                if not ok:
                    raise RuntimeError('输入未返回图像；已停止显示，未切换到回放。')
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                tensor, meta = preprocess(rgb, runner.size, runner.mean, runner.std)
                logits, elapsed = runner(tensor)
                if not np.isfinite(logits).all():
                    raise ValueError('模型输出包含非有限值，停止显示。')
                mask = restore_logits(logits, meta).argmax(-1).astype(np.uint8)
                views = dict(raw=rgb, overlay=overlay(rgb, mask), mask=COLORS[mask])
                encoded = {}
                for name, value in views.items():
                    h, w = value.shape[:2]
                    if w > 800:
                        value = cv2.resize(value, (800, max(1, round(h * 800 / w))))
                    success, data = cv2.imencode('.jpg', cv2.cvtColor(value, cv2.COLOR_RGB2BGR),
                                                 [cv2.IMWRITE_JPEG_QUALITY, 78])
                    if not success:
                        raise IOError('无法编码展示图像')
                    encoded[name] = data.tobytes()
                count += 1
                average_ms = elapsed if average_ms is None else .85 * average_ms + .15 * elapsed
                with self.condition:
                    self.images = encoded
                    self.sequence += 1
                    self.info.update(state='running', mode=mode, frames=count, gpu_ms=average_ms,
                                     fps=count / max(.001, time.monotonic() - started),
                                     coverage=float((mask > 0).mean() * 100), size=runner.size,
                                     message='回放：验证静态图序列，非实时摄像头。' if mode == 'replay'
                                     else '实时输入：画面在 NX 上推理，经 USB 网络传到电脑。')
                    self.condition.notify_all()
                self.stop_event.wait(max(0, interval - (time.monotonic() - frame_start)))
        except Exception as exc:
            with self.condition:
                self.images = {}
            self.update(state='error', message=str(exc), fps=None)
        finally:
            if capture is not None:
                capture.release()
            if runner is not None:
                runner.close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_data(self, content, kind, status=200):
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/':
            return self.send_data(Path(__file__).with_name('index.html').read_bytes(), 'text/html; charset=utf-8')
        if path == '/api/status':
            return self.send_data(json.dumps(self.server.viewer.status(), ensure_ascii=False).encode(),
                                  'application/json; charset=utf-8')
        if path.startswith('/snapshot/') or path.startswith('/stream/'):
            name = path.rsplit('/', 1)[-1]
            if name not in ('raw', 'overlay', 'mask'):
                return self.send_error(404)
            viewer = self.server.viewer
            if path.startswith('/snapshot/'):
                with viewer.condition:
                    data = viewer.images.get(name)
                return self.send_data(data or b'No frame', 'image/jpeg' if data else 'text/plain', 200 if data else 409)
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            sequence = -1
            try:
                while True:
                    with viewer.condition:
                        viewer.condition.wait_for(lambda: viewer.sequence != sequence and name in viewer.images, timeout=2)
                        data = viewer.images.get(name)
                        if not data and viewer.info['state'] in ('idle', 'error'):
                            return
                        if not data or viewer.sequence == sequence:
                            continue
                        sequence = viewer.sequence
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' +
                                     str(len(data)).encode() + b'\r\n\r\n' + data + b'\r\n')
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return
        self.send_error(404)

    def do_POST(self):
        origin = self.headers.get('Origin')
        if origin and urlparse(origin).netloc != self.headers.get('Host'):
            return self.send_error(403)
        try:
            if self.path == '/api/start':
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length < 1024:
                    raise ValueError('Invalid request size')
                self.server.viewer.start(json.loads(self.rfile.read(length))['mode'])
            elif self.path == '/api/stop':
                with self.server.viewer.control:
                    if not self.server.viewer.stop():
                        raise RuntimeError('输入正在退出，请稍后重试。')
            else:
                return self.send_error(404)
            self.send_data(b'{"ok":true}', 'application/json')
        except (ValueError, KeyError, RuntimeError) as exc:
            self.send_data(json.dumps({'error': str(exc)}, ensure_ascii=False).encode(), 'application/json; charset=utf-8', 400)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--package-dir', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--engine', type=Path)
    parser.add_argument('--onnx', type=Path, help='Local CPU UI validation only; labeled accordingly')
    parser.add_argument('--replay', type=Path)
    args = parser.parse_args()
    if not args.onnx and not args.engine:
        parser.error('Pass --engine for Jetson FP32 or --onnx for CPU verification')
    args.replay = args.replay or args.package_dir / 'demo/input_replay.mp4'
    sys.path.insert(0, str(args.package_dir.resolve()))
    viewer = Viewer(args)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.viewer = viewer
    print('Viewer: http://{}:{}/ (idle; choose an input)'.format(args.host, args.port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        viewer.stop()
        server.server_close()


if __name__ == '__main__':
    main()

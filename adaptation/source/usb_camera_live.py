"""USB camera preview and live segmentation using the validated NX FP32 engine.

Reuses the original model preprocessing and runner. Saves metrics only; it does
not save camera images/video. All output remains in the new user's cw2.
"""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import queue
import signal
import struct
import sys
import threading
import time
import uuid

ROOT = Path(os.environ.get('TEAM10_ROOT', str(Path(__file__).resolve().parents[1]))).resolve()
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from runtime import latency_summary, overlay, preprocess, restore_logits


class CameraReader:
    """One queued frame; stop the reader before releasing OpenCV's capture."""
    def __init__(self, capture):
        self.capture = capture
        self.queue = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.done = threading.Event()
        self.dropped = 0
        self.error = None
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            while not self.stop.is_set():
                ok, frame = self.capture.read()
                if not ok:
                    raise RuntimeError('Camera capture read failed')
                if self.stop.is_set():
                    break
                item = (frame, time.perf_counter())
                try:
                    self.queue.put_nowait(item)
                except queue.Full:
                    try:
                        self.queue.get_nowait()
                        self.dropped += 1
                    except queue.Empty:
                        pass
                    self.queue.put_nowait(item)
        except Exception as error:
            if not self.stop.is_set():
                self.error = str(error)
        finally:
            self.done.set()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
        self.capture.release()
        if self.thread.is_alive():
            self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise RuntimeError('Camera reader could not stop cleanly')


def query_camera(node):
    fd = os.open(str(node), os.O_RDONLY | os.O_NONBLOCK)
    try:
        data = bytearray(104)
        fcntl.ioctl(fd, 0x80685600, data, True)
        version, caps, device_caps = struct.unpack_from('III', data, 80)
        effective = device_caps if caps & 0x80000000 else caps
        return {'node':str(node), 'driver':bytes(data[:16]).split(b'\0')[0].decode(),
                'card':bytes(data[16:48]).split(b'\0')[0].decode(errors='replace'),
                'bus':bytes(data[48:80]).split(b'\0')[0].decode(errors='replace'),
                'video_capture':bool(effective & 1)}
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('preview','infer'), default='infer')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seconds', type=float, default=0)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--out')
    parser.add_argument('--engine', type=Path)
    parser.add_argument('--alignment', type=Path)
    args = parser.parse_args()
    stop_signal = {'value':None}
    def request_stop(signum, frame):
        stop_signal['value'] = signum
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    if args.seconds < 0:
        parser.error('--seconds must be nonnegative')
    output = Path(args.out).resolve() if args.out else ROOT/'nx_results'/('usb-'+uuid.uuid4().hex[:10])
    if ROOT not in output.parents:
        raise RuntimeError('Results must remain under the project root')
    output.mkdir(parents=True, exist_ok=False)
    record = {'status':'starting', 'mode':args.mode, 'source_type':'live_usb',
              'camera_media_saved':False, 'output_directory':str(output),
              'board_time':datetime.datetime.now().astimezone().isoformat(),
              'board_clock_needs_check':datetime.datetime.now().year < 2025,
              'requested_seconds':args.seconds}
    capture = reader = runner = None
    gpu_ms, total_ms, age_ms = [], [], []
    frame_count = 0
    started = None
    title = 'CW2 - USB Preview' if args.mode == 'preview' else 'CW2 - LIVE S1 FP32'
    try:
        candidates = [Path(args.device)] if args.device != 'auto' else sorted(Path('/dev').glob('video*'))
        cameras = []
        for node in candidates:
            try:
                info = query_camera(node)
                if info['video_capture'] and info['driver'] == 'uvcvideo':
                    cameras.append(info)
            except OSError:
                continue
        if not cameras:
            raise RuntimeError('No UVC video capture node available; check USB enumeration')
        record['camera'] = cameras[0]
        capture = cv2.VideoCapture(cameras[0]['node'], cv2.CAP_V4L2)
        if not capture.isOpened():
            raise RuntimeError('Cannot open UVC camera ' + cameras[0]['node'])
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        capture.set(cv2.CAP_PROP_FPS, 30)
        record['driver_buffer_request_accepted'] = bool(capture.set(cv2.CAP_PROP_BUFFERSIZE, 1))
        fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
        record['negotiated'] = {'width':capture.get(cv2.CAP_PROP_FRAME_WIDTH),
                                'height':capture.get(cv2.CAP_PROP_FRAME_HEIGHT),
                                'camera_reported_fps':capture.get(cv2.CAP_PROP_FPS),
                                'fourcc':''.join(chr((fourcc >> (i*8)) & 255) for i in range(4))}
        if args.mode == 'infer':
            from nano import TensorRTRunner
            if args.engine:
                engine=args.engine.resolve()
                alignment_path=args.alignment or engine.parent/'alignment/alignment.json'
                alignment=json.loads(Path(alignment_path).read_text())
                if not alignment.get('passed'):
                    raise RuntimeError('FP32 engine numerical validation is required')
            else:
                pointer=json.loads((ROOT/'nx_results/latest-validated.json').read_text())
                engine=Path(pointer['job_dir'])/'engines/S1_384_fp32.engine'
                alignment=json.loads((Path(pointer['job_dir'])/'alignment_fp32/alignment.json').read_text())
                if pointer.get('precision')!='fp32' or not alignment.get('passed'):
                    raise RuntimeError('A validated FP32 engine is required')
            runner = TensorRTRunner(engine)
            record.update({'model':'S1', 'precision':'fp32', 'engine':str(engine), 'input_size':runner.size})
            for _ in range(5):
                runner(np.zeros((1, 3, runner.size, runner.size), np.float32))
        if not args.headless:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title, 960 if runner else 640, 520)
        reader = CameraReader(capture)
        started = last_frame = time.perf_counter()
        reason = 'unknown'
        while True:
            if stop_signal['value'] is not None:
                reason = 'signal_' + str(stop_signal['value'])
                break
            if args.seconds and time.perf_counter() - started >= args.seconds:
                reason = 'duration_completed'
                break
            if not args.headless:
                key = cv2.waitKey(1) & 255
                if key in (27, ord('q')):
                    reason = 'user_closed'
                    break
            try:
                frame, captured = reader.queue.get(timeout=0.25)
            except queue.Empty:
                if reader.done.is_set() or time.perf_counter() - last_frame > 5:
                    raise RuntimeError('USB camera stopped delivering frames: ' + str(reader.error))
                continue
            begin = time.perf_counter()
            last_frame = begin
            if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
                raise RuntimeError('Camera did not deliver a BGR image')
            record['frame_shape'] = list(frame.shape)
            record['last_frame_brightness_std'] = float(frame.std())
            if runner:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                tensor, geometry = preprocess(rgb, runner.size, runner.mean, runner.std)
                logits, elapsed = runner(tensor)
                mask = restore_logits(logits, geometry).argmax(-1).astype(np.uint8)
                panel = cv2.cvtColor(np.concatenate([rgb, overlay(rgb, mask)], axis=1), cv2.COLOR_RGB2BGR)
                text = 'LIVE USB | S1 FP32 | input {} | GPU {:.1f} ms'.format(runner.size, elapsed)
                gpu_ms.append(elapsed)
                record['last_mask_class_counts'] = {str(int(k)):int(v) for k,v in zip(*np.unique(mask,return_counts=True))}
            else:
                panel = frame.copy()
                text = 'LIVE USB | RAW PREVIEW | {}x{}'.format(frame.shape[1],frame.shape[0])
            panel = cv2.copyMakeBorder(panel, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0,0,0))
            cv2.putText(panel,text,(8,22),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1)
            if not args.headless:
                cv2.imshow(title, panel)
            end = time.perf_counter()
            total_ms.append((end-begin)*1000)
            age_ms.append((end-captured)*1000)
            frame_count += 1
        if not frame_count and reason not in ('user_closed','signal_2','signal_15'):
            raise RuntimeError('No camera frames received')
        record.update({'status':'passed' if frame_count else 'stopped_before_frames', 'stop_reason':reason,
                       'duration_completed':reason == 'duration_completed'})
    except Exception as error:
        record.update({'status':'failed','error':str(error)})
        raise
    finally:
        elapsed = time.perf_counter()-started if started is not None else 0
        record.update({'frames':frame_count,'wall_seconds':elapsed,
                       'processed_fps_wall':frame_count/elapsed if elapsed else 0,
                       'gpu_inference':latency_summary(gpu_ms),
                       'processing_after_capture':latency_summary(total_ms),
                       'frame_age_after_capture_read':latency_summary(age_ms),
                       'queue_dropped_frames':reader.dropped if reader else 0,
                       'frame_age_definition':'From completed capture read, not sensor exposure timestamp',
                       'camera_fps_is_not_model_fps':True})
        if reader:
            reader.close()
        elif capture:
            capture.release()
        if runner:
            runner.close()
        if not args.headless:
            cv2.destroyAllWindows()
        (output/'result.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
        print(json.dumps(record,indent=2),flush=True)


if __name__ == '__main__':
    main()

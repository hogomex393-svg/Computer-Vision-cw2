"""Frozen model diagnosis on recorded RGB frames; diagnostic ROIs are NOT truth."""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO))
import cv2
import numpy as np
import torch
from models import build_model
from runtime import preprocess, restore_logits, overlay, read_image, write_image

sys.stdout.reconfigure(encoding='utf-8')

torch.set_num_threads(4)
PACKAGE = ROOT.parent
cases = [
    ('old75', ROOT/'source/nx_results/camera-review-20261119-133135/raw_frames/frame_00075.png', (210, 360, 340, 440)),
    ('old375', ROOT/'source/nx_results/camera-review-20261119-133135/raw_frames/frame_00375.png', (210, 360, 340, 440)),
    ('filled_new', ROOT/'source/nx_results/diagnosis-20261119-filled-845ff4/raw_frames/frame_00060.png', (265, 345, 390, 430)),
]
extra = ROOT/'source/window_centered.png'
if extra.exists():
    cases.append(('window', extra, None))
out = ROOT/'teacher-student'
out.mkdir(exist_ok=True)
rows, panels = [], {}
for name in ('T', 'S1', 'S3'):
    ck = torch.load(PACKAGE/'checkpoints'/('{}.pt'.format(name)), map_location='cpu', weights_only=False)
    config = ck['config']
    model = build_model(config, pretrained=False).eval()
    model.load_state_dict(ck['model'])
    print('MODEL', name, flush=True)
    for label, path, roi in cases:
        bgr = read_image(path)
        if bgr is None:
            raise FileNotFoundError(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tensor, meta = preprocess(rgb, 384, config['mean'], config['std'])
        started = time.perf_counter()
        with torch.inference_mode():
            logits = model(torch.from_numpy(tensor))['logits'].numpy()
        restored = restore_logits(logits, meta)
        prob = np.exp(restored - restored.max(-1, keepdims=True))
        prob /= prob.sum(-1, keepdims=True)
        mask = prob.argmax(-1).astype(np.uint8)
        row = dict(case=label, model=name, cpu_seconds=time.perf_counter()-started,
                   source=str(path), foreground_fraction=float((mask>0).mean()),
                   diagnostic_only=True, annotation_metrics_available=False)
        if roi:
            x0,y0,x1,y1=roi
            p = prob[y0:y1,x0:x1]
            row['roi_xyxy'] = roi
            row['roi_foreground_probability_mean'] = float((p[:,:,1]+p[:,:,2]).mean())
            row['roi_foreground_fraction'] = float((p.argmax(-1)>0).mean())
            row['roi_class_fractions'] = {str(c): float((p.argmax(-1)==c).mean()) for c in range(3)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        write_image(out/('{}_{}_mask.png'.format(label,name)), mask)
        np.savez_compressed(out/('{}_{}_probabilities.npz'.format(label,name)), probabilities=prob)
        panel = cv2.cvtColor(overlay(rgb,mask), cv2.COLOR_RGB2BGR)
        cv2.putText(panel,name+' | frozen 384 CPU diagnosis',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,255),1)
        panels.setdefault(label, [bgr]).append(panel)
    del model, ck
for label, images in panels.items():
    write_image(out/(label+'_comparison.png'),np.concatenate(images,axis=1))
(out/'metrics.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')

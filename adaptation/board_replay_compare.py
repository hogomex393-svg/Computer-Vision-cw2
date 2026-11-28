"""Recorded-input comparison only. No live capture, no default-engine changes."""
from pathlib import Path
import json,sys,time
R=Path.home()/'cw2'
sys.path.insert(0,str(R/'model-package-v2'))
import cv2,numpy as np
from nano import TensorRTRunner
from runtime import preprocess,restore_logits,overlay
folder=R/'algorithm-experiments/20261119-v4'
out=folder/'recorded-comparison'
out.mkdir(exist_ok=False)
pointer=json.loads((R/'nx_results/latest-validated.json').read_text())
engines=[Path(pointer['job_dir'])/'engines/S1_384_fp32.engine',folder/'candidate/candidate_v4_fp32.engine']
assert json.loads((folder/'candidate/alignment/alignment.json').read_text())['passed']
runners=[TensorRTRunner(p) for p in engines]
summary=[]
try:
    for run in runners:
        for _ in range(3):run(np.zeros((1,3,run.size,run.size),np.float32))
    for case,clip in [('filled','diagnosis-20261119-filled-845ff4'),('window','diagnosis-20261119-window-centred-f27238')]:
        source=R/'nx_results'/clip
        meta=json.loads((source/'recording.json').read_text())
        chosen=meta['frame_timestamps'][::4]
        duration=chosen[-1]['capture_seconds']-chosen[0]['capture_seconds']+4/15
        writer=cv2.VideoWriter(str(out/(case+'.avi')),cv2.VideoWriter_fourcc(*'MJPG'),len(chosen)/duration,(1920,512))
        if not writer.isOpened():raise RuntimeError('Cannot write comparison')
        count=0
        try:
            for item in chosen:
                bgr=cv2.imread(str(source/item['filename']))
                if bgr is None:raise FileNotFoundError(item['filename'])
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                images=[bgr]
                for run in runners:
                    x,geo=preprocess(rgb,run.size,run.mean,run.std)
                    y,_=run(x);mask=restore_logits(y,geo).argmax(-1).astype(np.uint8)
                    images.append(cv2.cvtColor(overlay(rgb,mask),cv2.COLOR_RGB2BGR))
                panel=np.concatenate(images,axis=1)
                panel=cv2.copyMakeBorder(panel,32,0,0,0,cv2.BORDER_CONSTANT,value=(0,0,0))
                for i,title in enumerate(['RECORDED SOURCE','BASELINE S1 FP32','EXPERIMENT V4 - PARTIAL FIT']):
                    cv2.putText(panel,title,(i*640+8,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                writer.write(panel)
                if count in (0,15,29):cv2.imwrite(str(out/(case+'_%02d.jpg'%count)),panel)
                count+=1
        finally:writer.release()
        summary.append(dict(case=case,frames=count,recorded_only=True,contains_adaptation_frames=True,not_accuracy=True))
        print(case,count,'RECORDED comparison complete',flush=True)
finally:
    for run in runners:run.close()
(out/'receipt.json').write_text(json.dumps(summary,indent=2))

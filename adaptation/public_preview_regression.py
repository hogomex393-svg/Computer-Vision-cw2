"""Qualitative sanity check on resized public figure previews; not benchmark mIoU."""
from pathlib import Path
import json,sys
R=Path(__file__).resolve().parent
repo=R.parent;sys.path.insert(0,str(repo))
import torch,cv2,numpy as np
from models import build_model
from runtime import read_image,write_image,preprocess,restore_logits,overlay
sys.stdout.reconfigure(encoding='utf-8');torch.set_num_threads(4)
out=R/'public-preview-regression';out.mkdir(exist_ok=True)
models=[('S1',R.parent/'checkpoints/S1.pt'),
        ('CANDIDATE_V4',R/'partial-occlusion-region-v4/S1_partial_camera_head_candidate.pt')]
source={}
for path in sorted((repo/'results/final').glob('fixed_*.jpg')):
    figure=read_image(path)
    # Documented figure columns: original / human overlay / baseline / selected.
    source[path.stem]=figure[:,:figure.shape[1]//4].copy()
panels={k:[v] for k,v in source.items()};masks={};rows=[]
for name,p in models:
    ck=torch.load(p,map_location='cpu',weights_only=False);m=build_model(ck['config'],pretrained=False).eval();m.load_state_dict(ck['model'])
    for case,bgr in source.items():
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);x,g=preprocess(rgb,384,ck['config']['mean'],ck['config']['std'])
        with torch.no_grad():v=m(torch.from_numpy(x))['logits'].numpy()
        mask=restore_logits(v,g).argmax(-1).astype(np.uint8)
        if name=='S1':masks[case]=mask
        else:rows.append(dict(case=case,changed_pixel_fraction=float((mask!=masks[case]).mean()),not_accuracy=True,not_full_test_evaluation=True))
        panel=cv2.cvtColor(overlay(rgb,mask),cv2.COLOR_RGB2BGR);cv2.putText(panel,name,(6,24),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1);panels[case].append(panel)
for name,imgs in panels.items():write_image(out/(name+'.png'),np.concatenate(imgs,axis=1))
(out/'diagnostic.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
print(json.dumps(rows),flush=True)

import json
from pathlib import Path
import sys
import argparse
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent))
import torch
import cv2
import numpy as np
from models import build_model
from runtime import preprocess,restore_logits,overlay,read_image,write_image
sys.stdout.reconfigure(encoding='utf-8')
torch.set_num_threads(4)
parser=argparse.ArgumentParser()
parser.add_argument('--hard-negatives',action='store_true')
parser.add_argument('--decoder-refine',action='store_true')
parser.add_argument('--region-balanced',action='store_true')
args=parser.parse_args()
out=R/('partial-occlusion-region-v4' if args.region_balanced else ('partial-decoder-hard-negative-v3' if args.decoder_refine else ('partial-head-hard-negative-v2' if args.hard_negatives else 'partial-head-candidate')))
spec=json.loads((out/'partial-labels.json').read_text(encoding='utf-8'))['samples']
for row in spec:
    row['path']=str((R/row['path']).resolve()) if not Path(row['path']).is_absolute() else row['path']
spec.append(dict(name='old375_same_clip_diagnostic',path=str(R/'source/nx_results/camera-review-20261119-133135/raw_frames/frame_00375.png'),boxes=[(210,365,330,430,1),(225,180,315,265,1),(420,15,510,60,0)]))
spec.append(dict(name='ceiling_angle_not_fitted',path=str(R/'source/window_frame.png'),boxes=[(290,100,490,245,0)]))
baseline=R.parent/'checkpoints/S1.pt'
rows=[];panels={}
for name,path in [('S1',baseline),('PARTIAL-CANDIDATE',out/'S1_partial_camera_head_candidate.pt')]:
    ck=torch.load(path,map_location='cpu',weights_only=False)
    m=build_model(ck['config'],pretrained=False).eval();m.load_state_dict(ck['model'])
    for item in spec:
        bgr=read_image(item['path']);rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        x,geo=preprocess(rgb,384,ck['config']['mean'],ck['config']['std'])
        with torch.no_grad():logits=m(torch.from_numpy(x))['logits'].numpy()
        restored=restore_logits(logits,geo);pred=restored.argmax(-1).astype(np.uint8)
        regions=[]
        for x0,y0,x1,y1,c in item['boxes']:
            regions.append(dict(xyxy=[x0,y0,x1,y1],supervised_class=c,
                                fraction_matching_partial_label=float((pred[y0:y1,x0:x1]==c).mean())))
        row=dict(case=item['name'],model=name,partial_region_fitting_only=True,not_independent_test=True,regions=regions)
        rows.append(row);print(json.dumps(row),flush=True)
        image=cv2.cvtColor(overlay(rgb,pred),cv2.COLOR_RGB2BGR)
        cv2.putText(image,name+' | recorded / diagnostic',(6,22),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,255),1)
        panels.setdefault(item['name'],[bgr]).append(image)
        write_image(out/(item['name']+'_'+name+'_mask.png'),pred)
        np.savez_compressed(out/(item['name']+'_'+name+'_reference.npz'),inputs=x,logits=logits)
for name,images in panels.items():write_image(out/(name+'_comparison.png'),np.concatenate(images,axis=1))
(out/'fitting_diagnostics.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')

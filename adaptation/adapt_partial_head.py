"""Experimental, CPU-friendly partial-label camera adaptation; never overwrites S1.

Interior rectangles are visually assigned diagnostic supervision, not full masks.
Results on these images are fitting diagnostics, NOT independent accuracy.
"""
import copy
import argparse
import hashlib
import json
from pathlib import Path
import sys

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R.parent))
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from models import build_model
from runtime import read_image, write_image, preprocess, letterbox, restore_logits, overlay

sys.stdout.reconfigure(encoding='utf-8')
torch.set_num_threads(4)
torch.manual_seed(42)
parser=argparse.ArgumentParser()
parser.add_argument('--hard-negatives',action='store_true')
parser.add_argument('--decoder-refine',action='store_true')
parser.add_argument('--region-balanced',action='store_true')
args=parser.parse_args()
if args.region_balanced: args.decoder_refine=True
if args.decoder_refine: args.hard_negatives=True
OUT = R / ('partial-occlusion-region-v4' if args.region_balanced else ('partial-decoder-hard-negative-v3' if args.decoder_refine else ('partial-head-hard-negative-v2' if args.hard_negatives else 'partial-head-candidate')))
OUT.mkdir(exist_ok=True)
base_path = R.parent / 'checkpoints/S1.pt'
old = R/'source/nx_results/camera-review-20261119-133135/raw_frames'
filled = R/'source/nx_results/diagnosis-20261119-filled-845ff4/raw_frames/frame_00060.png'
specs = [
    dict(name='old_cup_train',path=str(old/'frame_00075.png'),group='old_cup_session',
         boxes=[(210,365,330,430,1),(225,180,315,265,1),(420,15,510,60,0)]),
    dict(name='filled_train',path=str(filled),group='new_cup_session',
         boxes=[(280,355,375,425,1),(280,180,380,265,1),(25,8,165,35,0)]),
    dict(name='window_train',path=str(R/'source/window_centered.png'),group='window_session',
         boxes=[(245,170,400,230,0),(297,355,315,425,0),(465,345,545,405,2)]),
]
if args.hard_negatives:
    specs[0]['boxes'] += [(420,190,520,290,0),(400,60,520,110,0),(20,160,75,300,0),(370,395,410,425,0)]
    specs[1]['boxes'] += [(470,180,590,260,0),(20,360,180,430,0),(10,35,150,65,0)]
    specs[2]['boxes'] += [(160,290,260,310,0)]
if args.region_balanced:
    # Clearly visible foreground occluder core; not the glass behind it.
    specs[2]['boxes'] += [(371,447,387,465,0)]
preserve_weight=1.0 if args.hard_negatives else .2
provenance = dict(label_type='partial interior rectangles assigned by visual inspection',
                  ignore_index=255,full_boundary_ground_truth=False,
                  task='class 1 includes visible cup body, label and liquid; opaque curtain/ceiling are class 0',
                  independent_validation=False,requires_human_review_before_deployment=True,samples=specs)
(OUT/'partial-labels.json').write_text(json.dumps(provenance,indent=2,ensure_ascii=False),encoding='utf-8')
ck = torch.load(base_path,map_location='cpu',weights_only=False)
config = ck['config']
model = build_model(config,pretrained=False).eval()
model.load_state_dict(ck['model'])
features = []
hook = (model.refine[0].register_forward_pre_hook(lambda m,i: features.append(i[0].detach())) if args.decoder_refine
        else model.refine[0].register_forward_hook(lambda m,i,o: features.append(o.detach())))
cached = []
for row in specs:
    bgr = read_image(row['path'])
    if bgr is None: raise FileNotFoundError(row['path'])
    rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    mask = np.full(rgb.shape[:2],255,np.uint8)
    preview = bgr.copy()
    region_ids=np.zeros(rgb.shape[:2],np.uint8)
    for region_id,(x0,y0,x1,y1,c) in enumerate(row['boxes'],1):
        if not (0<=x0<x1<=rgb.shape[1] and 0<=y0<y1<=rgb.shape[0]): raise ValueError(row)
        mask[y0:y1,x0:x1]=c
        region_ids[y0:y1,x0:x1]=region_id
        cv2.rectangle(preview,(x0,y0),(x1,y1),[(30,30,230),(80,210,30),(30,150,245)][c],2)
        cv2.putText(preview,'label '+str(c),(x0,y0-4),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,255),1)
    write_image(OUT/(row['name']+'_partial_label_review.png'),preview)
    tensor, geo = preprocess(rgb,384,config['mean'],config['std'])
    _, target, _ = letterbox(rgb,384,mask)
    _, regions, _ = letterbox(rgb,384,region_ids)
    with torch.no_grad(): logits=model(torch.from_numpy(tensor))['logits'].detach()
    cached.append((features.pop(),torch.from_numpy(target.astype(np.int64))[None],logits.softmax(1),torch.from_numpy(regions.astype(np.int64))[None]))
hook.remove()
head = torch.nn.Sequential(copy.deepcopy(model.refine[0]),copy.deepcopy(model.classifier)) if args.decoder_refine else copy.deepcopy(model.classifier)
head.eval()  # Freeze BatchNorm running statistics even when its affine parameters train.
lr=.0003 if args.decoder_refine else .003
opt = torch.optim.Adam(head.parameters(),lr=lr)
anchor = [p.detach().clone() for p in head.parameters()]
history=[]
for step in range(300):
    opt.zero_grad()
    losses=[]
    for feat,target,prior,regions in cached:
        pred=F.interpolate(head(feat),size=(384,384),mode='bilinear',align_corners=False)
        ce=F.cross_entropy(pred,target,ignore_index=255,reduction='none')
        if args.region_balanced:
            terms=[]
            for c in range(3):
                ids=torch.unique(regions[(target==c)&(regions!=255)&(regions>0)])
                if len(ids):terms.append(torch.stack([ce[(regions==rid)&(target==c)].mean() for rid in ids]).mean())
        else:
            terms=[ce[target==c].mean() for c in range(3) if (target==c).any()]
        fit=torch.stack(terms).mean()
        kl=F.kl_div(pred.log_softmax(1),prior,reduction='none').sum(1)
        preserve=kl[target==255].mean()
        losses.append(fit+preserve_weight*preserve)
    loss=torch.stack(losses).mean()+.001*sum((p-a).square().mean() for p,a in zip(head.parameters(),anchor))
    if not torch.isfinite(loss): raise FloatingPointError('Adaptation loss nonfinite')
    loss.backward();opt.step()
    if step%50==0 or step==299:
        entry=dict(step=step+1,loss=float(loss.detach()))
        history.append(entry); print(json.dumps(entry),flush=True)
if args.decoder_refine:
    model.refine[0].load_state_dict(head[0].state_dict())
    model.classifier.load_state_dict(head[1].state_dict())
else:
    model.classifier.load_state_dict(head.state_dict())
new = copy.deepcopy(ck)
new['model']=model.state_dict()
new['config']=dict(config,experiment='S1_partial_camera_head_candidate')
new['adaptation']=dict(source_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest(),
                       annotation=provenance,steps=300,updated_module='last decoder refinement and classifier' if args.decoder_refine else 'classifier only',
                       preserve_unlabelled_kl_weight=preserve_weight,learning_rate=lr,
                       region_balanced_cross_entropy=args.region_balanced,
                       independent_validation=False,approved_for_default=False)
new['identity']=hashlib.sha256(json.dumps(new['adaptation'],sort_keys=True).encode()).hexdigest()
new.pop('validation',None)
new.pop('validation_manifest_sha256',None)
torch.save(new,OUT/'S1_partial_camera_head_candidate.pt')
(OUT/'training.json').write_text(json.dumps(dict(history=history,metadata=new['adaptation']),indent=2,ensure_ascii=False),encoding='utf-8')
print('Saved experimental candidate; not installed or independently validated.',flush=True)

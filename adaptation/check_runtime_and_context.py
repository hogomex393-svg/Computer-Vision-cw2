import json,sys
from pathlib import Path
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent))
import cv2,numpy as np,torch
from models import build_model
from runtime import read_image,write_image,preprocess,restore_logits,overlay
sys.stdout.reconfigure(encoding='utf-8');torch.set_num_threads(4)
out=R/'runtime-context-diagnosis';out.mkdir(exist_ok=True)
ck=torch.load(R.parent/'checkpoints/S1.pt',map_location='cpu',weights_only=False)
m=build_model(ck['config'],pretrained=False).eval();m.load_state_dict(ck['model'])
rows=[]
for label,file,keep,roi in [
 ('old75',R/'source/nx_results/camera-review-20261119-133135/raw_frames/frame_00075.png',(160,35,390,478),(210,360,340,440)),
 ('new60',R/'source/nx_results/diagnosis-20261119-filled-845ff4/raw_frames/frame_00060.png',(225,35,470,475),(265,345,390,430))]:
    bgr=read_image(file);x0,y0,x1,y1=keep;a,b,c,d=roi
    variants={'original':bgr.copy(),'grey_background':np.full_like(bgr,127),
              'blurred_background':cv2.GaussianBlur(bgr,(41,41),0)}
    panels=[]
    for variant,img in variants.items():
        img[y0:y1,x0:x1]=bgr[y0:y1,x0:x1]
        assert np.array_equal(img[y0:y1,x0:x1],bgr[y0:y1,x0:x1])
        rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB);tensor,geo=preprocess(rgb,384,ck['config']['mean'],ck['config']['std'])
        with torch.no_grad():logits=m(torch.from_numpy(tensor))['logits'].numpy()
        r=restore_logits(logits,geo);p=np.exp(r-r.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
        mask=p.argmax(-1).astype(np.uint8)
        row=dict(case=label,variant=variant,cup_pixels_unchanged=True,synthetic_diagnostic_not_accuracy=True,
                 roi_foreground_mean=float(p[b:d,a:c,1:].sum(-1).mean()),
                 roi_thing_fraction=float((mask[b:d,a:c]==1).mean()))
        if label=='old75' and variant=='original':
            refpath=R/'source/nx_results/camera-review-20261119-133135/analysis384/masks/frame_00075.png'
            reference=cv2.imdecode(np.fromfile(str(refpath),np.uint8),cv2.IMREAD_UNCHANGED)
            row['pytorch_vs_saved_NX_fp32_mask_agreement']=float((mask==reference).mean())
        print(json.dumps(row),flush=True);rows.append(row)
        panel=cv2.cvtColor(overlay(rgb,mask),cv2.COLOR_RGB2BGR)
        cv2.putText(panel,variant,(8,24),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),1);panels.append(panel)
    write_image(out/(label+'_context.png'),np.concatenate(panels,axis=1))
(out/'metrics.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')

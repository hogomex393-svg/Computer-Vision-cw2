from pathlib import Path
import hashlib,json,torch
root=Path(__file__).resolve().parent
base=root.parent/'checkpoints/S1.pt'
ck=torch.load(base,map_location='cpu',weights_only=False)
rows=[]
for name in ['partial-head-candidate','partial-head-hard-negative-v2','partial-decoder-hard-negative-v3','partial-occlusion-region-v4']:
    current=torch.load(root/name/'S1_partial_camera_head_candidate.pt',map_location='cpu',weights_only=False)
    changed=[k for k,v in ck['model'].items() if not torch.equal(v,current['model'][k])]
    assert all(k.startswith(('refine.0.','classifier.')) for k in changed)
    assert all(torch.isfinite(v).all() for v in current['model'].values())
    rows.append(dict(candidate=name,changed_keys=changed,encoder_unchanged=True,independent_validation=False))
receipt=dict(original_checkpoint_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),candidates=rows)
(root/'checkpoint-integrity.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print('Four candidates checked; only expected modules changed; all parameters finite; original weights unchanged.')

"""Export diagnostic candidate with random AND real camera numerical references."""
import hashlib,json,sys,argparse
from pathlib import Path
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent))
import cv2,numpy as np,torch,onnxruntime as ort
from learning import export_model,restore_model
from runtime import preprocess,read_image
sys.stdout.reconfigure(encoding='utf-8');torch.set_num_threads(4)
parser=argparse.ArgumentParser();parser.add_argument('--region-balanced',action='store_true');args=parser.parse_args()
folder=R/('partial-occlusion-region-v4' if args.region_balanced else 'partial-decoder-hard-negative-v3')
cp=folder/'S1_partial_camera_head_candidate.pt'
dst=folder/('S1_occlusion_region_v4_384.onnx' if args.region_balanced else 'S1_partial_decoder_v3_384.onnx')
export_model(cp,dst,opset=11)
model,ck=restore_model(cp)
inference=model.inference_model()
metadata=json.loads(dst.with_suffix('.json').read_text())
ref=dst.with_suffix('.reference.npz')
with np.load(ref) as z: inputs=list(z['inputs']);outputs=list(z['logits'])
options=ort.SessionOptions();options.intra_op_num_threads=4
session=ort.InferenceSession(str(dst),sess_options=options,providers=['CPUExecutionProvider'])
samples=json.loads((folder/'partial-labels.json').read_text(encoding='utf-8'))['samples']
samples.append(dict(path=str(R/'source/window_frame.png'),name='unfitted_ceiling_angle'))
for row in samples:
    row['path']=str((R/row['path']).resolve()) if not Path(row['path']).is_absolute() else row['path']
    rgb=cv2.cvtColor(read_image(row['path']),cv2.COLOR_BGR2RGB)
    x,_=preprocess(rgb,384,ck['config']['mean'],ck['config']['std'])
    with torch.no_grad():y=inference(torch.from_numpy(x)).numpy()
    actual=session.run(None,{'image':x})[0]
    np.testing.assert_allclose(actual,y,rtol=.002,atol=.0002)
    agree=float((actual.argmax(1)==y.argmax(1)).mean())
    if agree<.999:raise RuntimeError('Real-frame export agreement below threshold')
    difference=np.abs(actual-y)
    metadata['comparisons'].append(dict(source='real_camera:'+row['name'],max_abs=float(difference.max()),
                                        mean_abs=float(difference.mean()),mask_agreement=agree))
    inputs.append(x);outputs.append(y)
np.savez_compressed(ref,inputs=np.stack(inputs),logits=np.stack(outputs))
metadata['reference_sha256']=hashlib.sha256(ref.read_bytes()).hexdigest()
metadata['experimental_only']=True
metadata['default_approved']=False
metadata['independent_validation_completed']=False
metadata['adaptation_note']='Partial labels, three scenes, fixed-feature adaptation. Not a general accuracy claim.'
dst.with_suffix('.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
print(json.dumps(dict(export=str(dst),numerical_reference_count=len(inputs),max_error=max(x['max_abs'] for x in metadata['comparisons']),mask_agreement_min=min(x['mask_agreement'] for x in metadata['comparisons'])),indent=2),flush=True)

import ast,hashlib,json,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent
folder=root/'partial-occlusion-region-v4'
s=(root.parent/'deployment/usb_camera_experimental_v4.py').read_text(encoding='utf-8')
ast.parse(s,feature_version=(3,8))
launcher=root/'usb_camera_experimental_v4.py'
launcher.write_text(s,encoding='utf-8')
payload=[p for p in folder.iterdir() if p.suffix in ('.onnx','.json','.png','.pt') or p.name=='S1_occlusion_region_v4_384.reference.npz']
out=root/'candidate-v4-upload.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for p in payload:z.write(p,'candidate/'+p.name)
    z.write(launcher,launcher.name)
    for name in ['adapt_partial_head.py','evaluate_partial_candidate.py','export_experimental_candidate.py','check_runtime_and_context.py','compare_teacher_student.py']:
        z.write(root/name,'source/'+name)
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(set(z.namelist()))
receipt=dict(bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),experimental_only=True,default_replaced=False)
(root/'candidate-v4-upload.receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps(receipt),flush=True)

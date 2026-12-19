"""Read artifact evidence without assuming class IDs or executing untrusted checkpoints."""
import json
import platform
from pathlib import Path
import onnx
import onnxruntime as ort
import importlib.metadata

root=Path(__file__).resolve().parents[1]
report={'python':platform.python_version(),'platform':platform.platform(),'available_providers':ort.get_available_providers(),
        'packages':{p:importlib.metadata.version(p) for p in ['ultralytics','onnx','numpy','opencv-python','fastapi']},'models':[]}
for path in (root/'models').glob('*.onnx'):
    model=onnx.load(str(path))
    report['models'].append({'name':path.name,'size_bytes':path.stat().st_size,'metadata':{x.key:x.value for x in model.metadata_props},
        'outputs':[{'name':o.name,'shape':[d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]} for o in model.graph.output]})
print(json.dumps(report,indent=2))

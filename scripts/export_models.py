"""Explicitly export YOLO26 heads using the installed Ultralytics API.

Requires the original trusted .pt checkpoint (not present in this repository).
Exports to a new directory; existing ONNX artifacts are never overwritten.
"""
import argparse
import shutil
from pathlib import Path
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT
import onnx

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--half',action='store_true')
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    if 'end2end' not in DEFAULT_CFG_DICT: raise SystemExit('Installed Ultralytics does not expose end2end export flag')
    args.output.mkdir(parents=True,exist_ok=False)
    copied=args.output/'reference.pt';shutil.copy2(args.checkpoint,copied)
    for name,end2end in [('best_o2m',False),('best_o2o',True)]:
        output=Path(YOLO(str(copied)).export(format='onnx',end2end=end2end,nms=False,imgsz=640,batch=1,half=args.half,device=args.device))
        metadata={p.key:p.value for p in onnx.load(str(output)).metadata_props}
        if metadata.get('end2end','').lower()!=str(end2end).lower(): raise RuntimeError('Exported head metadata does not match request')
        output.rename(args.output/(name+'.onnx'))

import ast
import json
import os
import time
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Protocol
import cv2
import numpy as np
from ..core.config import DATA, EXPECTED, MODEL_DIR
from ..schemas.types import Detection

CUDA_PROVIDER = 'CUDAExecutionProvider'
CPU_PROVIDER = 'CPUExecutionProvider'

class CudaUnavailableError(RuntimeError):
    pass

def preload_cuda(ort):
    # A CUDA 12 PyTorch build also loads libraries needed by cuDNN at runtime.
    try:
        torch_version = version('torch')
    except PackageNotFoundError:
        torch_version = ''
    if '+cu12' in torch_version:
        import torch
    elif hasattr(ort, 'preload_dlls'):
        if os.name == 'nt':
            # cuDNN loads additional engine DLLs by name on the first convolution.
            # Include the wheel directories in this process's Windows DLL search path.
            wheel_root = Path(ort.__file__).resolve().parent.parent / 'nvidia'
            if wheel_root.is_dir():
                dll_folders = [str(folder) for folder in sorted(wheel_root.glob('*/bin')) if folder.is_dir()]
                current_path = os.environ.get('PATH', '').split(os.pathsep)
                os.environ['PATH'] = os.pathsep.join(dict.fromkeys([*dll_folders, *current_path]))
        ort.preload_dlls()

class InferenceBackend(Protocol):
    names: dict
    info: dict
    def predict(self, image): ...
    def close(self): ...

def semantic_names(metadata, explicit=None, require=True):
    names = ast.literal_eval(metadata.get('names', '{}'))
    if isinstance(names, list):
        names = dict(enumerate(names))
    names = {int(k): str(v).lower() for k,v in names.items()}
    ids = set(range(len(EXPECTED)))
    if explicit and (set(explicit) != ids or set(explicit.values()) != EXPECTED):
        raise ValueError('Invalid class mapping')
    if set(names) == ids and set(names.values()) == EXPECTED:
        return names
    if names and (set(names) != ids or not all(name.isdecimal() for name in names.values())):
        raise ValueError('Model metadata must contain each expected class exactly once')
    if explicit:
        return explicit
    if require:
        raise ValueError('CLASS_MAPPING_REQUIRED: metadata contains numeric names; configure verified class_mapping')
    return names

def resolve_class_mapping(metadata, explicit, require=True):
    # Models can use different class orders. Downstream tracking and rendering share the configured IDs.
    native = semantic_names(metadata, explicit, require)
    canonical = explicit or native
    by_name = {name: class_id for class_id, name in canonical.items()}
    return canonical, {class_id: by_name[name] for class_id, name in native.items()}

def letterbox(image, height, width):
    h,w = image.shape[:2]
    ratio = min(width/w, height/h)
    nw,nh = round(w*ratio),round(h*ratio)
    left,top = (width-nw)//2,(height-nh)//2
    resized = cv2.resize(image,(nw,nh))
    padded = cv2.copyMakeBorder(resized,top,height-nh-top,left,width-nw-left,cv2.BORDER_CONSTANT,value=(114,114,114))
    return padded,ratio,(left,top)

def parse_output(output, classes, end2end, floor, iou,timings=None):
    array = np.asarray(output)
    if array.ndim != 3 or array.shape[0] != 1:
        raise ValueError(f'Unsupported detection tensor: {array.shape}')
    rows = array[0]
    if end2end:
        if timings is not None: timings['nms_ms']=None
        if rows.shape[-1] != 6:
            raise ValueError(f'Expected end-to-end [B,N,6], got {array.shape}')
        rows = rows[np.isfinite(rows).all(axis=1) & (rows[:,4] >= floor)]
        if len(rows) and (np.any(rows[:,5] != rows[:,5].astype(int)) or np.any(rows[:,5] < 0) or np.any(rows[:,5] >= classes)):
            raise ValueError('Output class IDs outside metadata')
        return rows
    if rows.shape[0] == 4+classes:
        rows = rows.T
    elif rows.shape[1] != 4+classes:
        raise ValueError(f'Expected raw 4+{classes} channels, got {array.shape}')
    ids = rows[:,4:].argmax(axis=1)
    scores = rows[np.arange(len(rows)),4+ids]
    valid = np.isfinite(rows).all(axis=1) & (scores >= floor)
    rows,ids,scores = rows[valid],ids[valid],scores[valid]
    boxes = rows[:,:4].copy()
    boxes[:,:2] -= boxes[:,2:]/2
    selected = []
    nms_start=time.perf_counter_ns()
    for cls in np.unique(ids):
        indices = np.flatnonzero(ids == cls)
        keep = cv2.dnn.NMSBoxes(boxes[indices].tolist(),scores[indices].tolist(),floor,iou)
        selected.extend(indices[np.asarray(keep,dtype=int).reshape(-1)].tolist())
    if timings is not None: timings['nms_ms']=(time.perf_counter_ns()-nms_start)/1e6
    boxes[:,2:] += boxes[:,:2]
    return np.column_stack((boxes,scores,ids))[selected] if selected else np.empty((0,6))

class OnnxBackend:
    def __init__(self, settings, require_mapping=True):
        import onnxruntime as ort
        self.settings = settings
        requested = settings.provider
        require_cuda = requested == CUDA_PROVIDER
        available = ort.get_available_providers()
        if requested == 'auto':
            requested = CUDA_PROVIDER if CUDA_PROVIDER in available else CPU_PROVIDER
        if require_cuda and CUDA_PROVIDER not in available:
            raise CudaUnavailableError('CUDA is unavailable in this Python environment. Install the GPU dependencies with scripts/setup.ps1.')

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        providers = [CPU_PROVIDER]
        if requested == CUDA_PROVIDER:
            try:
                preload_cuda(ort)
            except (ImportError, OSError, RuntimeError) as exc:
                if require_cuda:
                    raise CudaUnavailableError('Could not load the CUDA 12/cuDNN 9 libraries.') from exc
                warnings.warn(f'CUDA library preload failed: {exc}')
            options.enable_profiling = True
            options.profile_file_prefix = str(DATA / 'onnx-provider-diagnostic')
            providers = [(CUDA_PROVIDER, {'device_id': 0})]
            if require_cuda:
                options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
            else:
                providers.append(CPU_PROVIDER)

        model_path = MODEL_DIR / settings.model
        if not model_path.is_file():
            raise FileNotFoundError(f'Model not found: {settings.model}')
        try:
            self.session = ort.InferenceSession(str(model_path), options, providers=providers)
        except Exception as exc:
            if require_cuda:
                raise CudaUnavailableError('Could not load the ONNX model in CUDA-only mode. Check the NVIDIA driver and CUDA/cuDNN libraries.') from exc
            raise
        active = self.session.get_providers()
        if require_cuda:
            if CUDA_PROVIDER not in active:
                self.close()
                raise CudaUnavailableError('CUDA failed to initialize. Check the NVIDIA driver and CUDA 12/cuDNN 9 libraries.')
            self.session.disable_fallback()

        metadata = self.session.get_modelmeta().custom_metadata_map
        self.names, self.class_ids = resolve_class_mapping(metadata, settings.class_mapping, require_mapping)
        self.end2end = metadata.get('end2end','').lower() == 'true'
        args = ast.literal_eval(metadata.get('args','{}'))
        self.end2end = self.end2end or bool(args.get('nms'))
        inp = self.session.get_inputs()[0]
        if len(inp.shape) != 4 or inp.shape[0] != 1 or inp.shape[1] != 3 or not all(isinstance(x,int) for x in inp.shape[2:]):
            raise ValueError(f'Unsupported input shape {inp.shape}; export static batch=1 NCHW')
        self.input_name,self.height,self.width = inp.name,inp.shape[2],inp.shape[3]
        self.dtype = np.float16 if inp.type == 'tensor(float16)' else np.float32
        selected = active[0]
        fallback = selected != requested
        if fallback:
            warnings.warn('Requested execution provider unavailable; falling back to CPU')
        self.info = dict(backend='ONNX',requested_provider=settings.provider,selected_provider=selected,active_providers=active,
                         cuda_required=require_cuda,
                         warning='CPU fallback' if fallback else None,input_shape=inp.shape,
                         output_shapes=[o.shape for o in self.session.get_outputs()],
                         end2end=self.end2end,names=self.names,export_version=metadata.get('version'))
        if options.enable_profiling:
            try:
                counts = self._profile_execution()
            except Exception as exc:
                self.close()
                if require_cuda:
                    raise CudaUnavailableError('CUDA inference failed during warm-up. Check the NVIDIA driver and CUDA/cuDNN libraries.') from exc
                raise
            self.info['executed_provider_nodes'] = counts
            if not counts.get(CUDA_PROVIDER):
                self.info.update(selected_provider=CPU_PROVIDER, warning='CPU fallback: CUDA executed no model nodes')
            if require_cuda and (not counts.get(CUDA_PROVIDER) or counts.get(CPU_PROVIDER)):
                self.close()
                raise CudaUnavailableError('The model could not execute all of its profiled nodes on CUDA.')

    def _profile_execution(self):
        profile_path = None
        try:
            try:
                sample = np.zeros((1, 3, self.height, self.width), dtype=self.dtype)
                self.session.run(None, {self.input_name: sample})
            finally:
                profile_file = self.session.end_profiling()
                if profile_file:
                    profile_path = Path(profile_file)
            if profile_path is None:
                raise RuntimeError('ONNX Runtime did not produce a provider profile')
            counts = {}
            for event in json.loads(profile_path.read_text('utf-8')):
                provider = event.get('args', {}).get('provider')
                if provider:
                    counts[provider] = counts.get(provider, 0) + 1
            return counts
        finally:
            if profile_path is not None:
                profile_path.unlink(missing_ok=True)

    def predict(self,image):
        start = time.perf_counter_ns()
        padded,ratio,(left,top) = letterbox(image,self.height,self.width)
        tensor = np.ascontiguousarray(padded[:,:,::-1].transpose(2,0,1)[None],dtype=self.dtype)/self.dtype(255)
        pre = time.perf_counter_ns()
        output = self.session.run(None,{self.input_name:tensor})[0]
        infer = time.perf_counter_ns()
        detail={}
        rows = parse_output(output,len(self.names),self.end2end,self.settings.detection_floor,self.settings.nms_iou,detail)
        detections=[]
        for row in rows:
            box=(row[:4]-np.array([left,top,left,top]))/ratio
            box[[0,2]]=np.clip(box[[0,2]],0,image.shape[1])
            box[[1,3]]=np.clip(box[[1,3]],0,image.shape[0])
            if box[2] > box[0] and box[3] > box[1]:
                detections.append(Detection(box, float(row[4]), self.class_ids[int(row[5])]))
        end=time.perf_counter_ns()
        return detections,dict(
            preprocessing_ms=(pre-start)/1e6,
            inference_ms=(infer-pre)/1e6,
            postprocessing_ms=(end-infer)/1e6,
            ai_total_ms=(end-start)/1e6,
            **detail,
        )

    def close(self):
        self.session = None

class TorchBackend:
    def __init__(self,settings,require_mapping=True):
        import torch
        from ultralytics import YOLO
        use_cuda = settings.provider != CPU_PROVIDER and torch.cuda.is_available()
        if settings.provider == CUDA_PROVIDER and not use_cuda:
            raise CudaUnavailableError('This .pt model requires a CUDA-enabled PyTorch build. Select an ONNX model to use ONNX Runtime CUDA.')
        self.settings=settings
        self.model=YOLO(str(MODEL_DIR/settings.model))
        metadata = {'names': repr(self.model.names)}
        self.names, self.class_ids = resolve_class_mapping(metadata, settings.class_mapping, require_mapping)
        self.device = 'cuda:0' if use_cuda else 'cpu'
        self.info=dict(backend='PyTorch',active_providers=[self.device],names=self.names)

    def predict(self,image):
        import torch
        sync = self.device.startswith('cuda') and torch.cuda.is_available()
        if sync:
            torch.cuda.synchronize()
        start = time.perf_counter_ns()
        r = self.model.predict(
            image,
            conf=self.settings.detection_floor,
            iou=self.settings.nms_iou,
            device=self.device,
            verbose=False,
        )[0]
        if sync:
            torch.cuda.synchronize()
        total_ms = (time.perf_counter_ns() - start) / 1e6
        speed = {k + '_ms': v for k, v in r.speed.items()}
        speed.setdefault('preprocessing_ms', speed.get('preprocess_ms'))
        speed.setdefault('postprocessing_ms', speed.get('postprocess_ms'))
        speed['ai_total_ms'] = total_ms
        detections = [
            Detection(x[:4], float(x[4]), self.class_ids[int(x[5])])
            for x in r.boxes.data.cpu().numpy()
        ]
        return detections, speed

    def close(self):
        self.model=None
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()

def create_backend(settings,require_mapping=True):
    return (TorchBackend if settings.model.endswith('.pt') else OnnxBackend)(settings,require_mapping)

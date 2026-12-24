import json
import os
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field, model_validator,ConfigDict
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / '.env',encoding='utf-8-sig')
DATA = Path(os.getenv('SHSMS_DATA_DIR', str(ROOT / 'data'))).resolve()
DATA.mkdir(parents=True, exist_ok=True)
MODEL_DIR = ROOT / 'models'
CLASS_CONFIG = json.loads((MODEL_DIR / 'classes.json').read_text('utf-8'))
EXPECTED = {'blue', 'white', 'yellow', 'red', 'none', 'correct', 'person', 'orange', 'wrong'}

class Settings(BaseModel):
    model_config=ConfigDict(extra='forbid')
    model: str = 'best_o2m.onnx'
    provider: Literal['auto','CPUExecutionProvider', 'CUDAExecutionProvider'] = 'CUDAExecutionProvider'
    class_mapping: dict[int, str] = Field(default_factory=lambda:{int(k):v for k,v in CLASS_CONFIG['names'].items()})
    box_convention: Literal['unverified', 'head', 'person'] = 'head'
    class_scopes: dict[str, Literal['head','person']] = Field(default_factory=lambda:CLASS_CONFIG['scopes'].copy())
    scope_verification: dict[str,str] = Field(default_factory=lambda:CLASS_CONFIG['scope_verification'].copy())
    head_region_fraction: float = Field(CLASS_CONFIG['head_region_fraction'], ge=.25, le=1)
    head_top_padding: float = Field(.05, ge=0, le=.25)
    minimum_match_score: float = Field(CLASS_CONFIG['minimum_match_score'], ge=.1,le=1)
    status_agnostic_nms: bool = True
    reid_enabled: bool = True
    reid_memory_seconds: float = Field(10.0, ge=0, le=60)
    reid_threshold: float = Field(.80, ge=.3, le=.98)
    person_dedupe_iou: float = Field(.75, ge=.3, le=.99)
    persist_track_ids: bool = True
    brief_occlusion_frames: int = Field(0, ge=0, le=10)
    target_fps: float = Field(20, ge=1, le=120)
    playback_speed: float = Field(1, ge=.1, le=4)
    playback_drop_frames: bool = False
    preview_max_width: int = Field(1280,ge=320,le=3840)
    buffer_size: int = Field(3, ge=1, le=32)
    detection_floor: float = Field(.1, ge=.01, le=.25)
    nms_iou: float = Field(.5, gt=0, lt=1)
    temporal_window: float = Field(1, ge=.1, le=10)
    voting_threshold: float = Field(.6, ge=.5, le=1)
    min_observations: int = Field(5, ge=2, le=100)
    wrong_threshold: float = Field(.25, ge=0, le=1)
    none_threshold: float = Field(.30, ge=0, le=1)
    correct_threshold: float = Field(.45, ge=0, le=1)
    confirmation_seconds: float = Field(1, ge=.1, le=60)
    max_observation_gap: float = Field(.75, ge=.05, le=10)
    lost_seconds: float = Field(2, ge=.1, le=60)
    reentry_merge_seconds: float = Field(10.0, ge=0, le=300)
    cooldown_seconds: float = Field(60, ge=1, le=86400)
    reminders_enabled: bool = False
    retention_days: int = Field(30, ge=1, le=3650)
    crop_evidence: bool = True
    blur_external: bool = True
    external_simulation: bool = False
    supabase_enabled: bool = False
    telegram_enabled: bool = False
    show_boxes: bool = True
    show_head_boxes: bool = True
    show_confidence: bool = True
    show_track_id: bool = True
    roi: tuple[float, float, float, float] | None = None

    @model_validator(mode='after')
    def validate_mapping(self):
        if self.class_mapping and (set(self.class_mapping) != set(range(9)) or set(self.class_mapping.values()) != EXPECTED):
            raise ValueError('Explicit mapping must contain each ID 0–8 and each expected semantic class exactly once')
        if Path(self.model).name != self.model or Path(self.model).suffix not in {'.onnx', '.pt'}:
            raise ValueError('Model must be a filename in models/')
        if self.roi and not (0 <= self.roi[0] < self.roi[2] <= 1 and 0 <= self.roi[1] < self.roi[3] <= 1):
            raise ValueError('ROI must be normalized x1,y1,x2,y2')
        if set(self.class_scopes)!=EXPECTED or set(self.scope_verification)!=EXPECTED:
            raise ValueError('Scopes and verification must contain all nine semantic classes')
        return self

def load_settings():
    path = DATA / 'settings.json'
    if path.exists():
        raw = json.loads(path.read_text('utf-8'))
    else:
        # Containers without a persistent disk lose settings.json; their defaults come from the environment.
        raw = json.loads(os.getenv('SHSMS_DEFAULT_SETTINGS') or '{}')
    if isinstance(raw, dict):
        raw.pop('mqtt_enabled', None)
    return Settings.model_validate(raw)

def save_settings(settings):
    path = DATA / 'settings.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(settings.model_dump_json(indent=2), encoding='utf-8')
    temp.replace(path)

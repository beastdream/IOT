from dataclasses import dataclass, field
import numpy as np

@dataclass
class Detection:
    box: np.ndarray
    confidence: float
    class_id: int

@dataclass
class Frame:
    image: np.ndarray
    sequence: int
    media_time: float
    received_ns: int
    queued_ns: int = 0

@dataclass
class Person:
    track_id: int
    box: np.ndarray
    confidence: float
    status: str = 'UNKNOWN'
    helmet_confidence: float = 0
    association_confidence: float = 0
    color: str | None = None
    first_seen: float = 0
    last_seen: float = 0
    violation_duration: float = 0
    helmet_box: np.ndarray | None = None
    color_box: np.ndarray | None = None

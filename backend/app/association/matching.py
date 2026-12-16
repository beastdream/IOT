import numpy as np
from scipy.optimize import linear_sum_assignment

STATUSES = {'correct': 'CORRECT', 'wrong': 'WRONG', 'none': 'NONE'}
COLORS = {'blue', 'white', 'yellow', 'red', 'orange'}


def _box_iou(a, b):
    overlap = np.maximum(0.0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    inter = float(np.prod(overlap))
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, float(np.prod(a[2:] - a[:2])))
    area_b = max(1.0, float(np.prod(b[2:] - b[:2])))
    return inter / max(1.0, area_a + area_b - inter)


def _dedupe_status_candidates(candidates, iou_thresh=0.55):
    if len(candidates) <= 1:
        return candidates
    ordered = sorted(candidates, key=lambda d: d.confidence, reverse=True)
    kept = []
    for det in ordered:
        if all(_box_iou(det.box, other.box) < iou_thresh for other in kept):
            kept.append(det)
    return kept


def spatial_score(person, box, convention, head_fraction=.55, top_padding=0.0):
    p = np.asarray(person, dtype=float).copy()
    if convention == 'head':
        height = p[3] - p[1]
        p[3] = p[1] + head_fraction * height
        if top_padding > 0:
            p[1] = max(0.0, p[1] - top_padding * height)
    overlap = np.maximum(0, np.minimum(p[2:], box[2:]) - np.maximum(p[:2], box[:2]))
    intersection = float(np.prod(overlap))
    area = max(1, float(np.prod(box[2:] - box[:2])))
    pa = max(1, float(np.prod(p[2:] - p[:2])))
    ios = intersection / min(area, pa)
    center = (box[:2] + box[2:]) / 2
    inside = float(np.all(center >= p[:2]) and np.all(center <= p[2:]))
    distance = np.linalg.norm((center - (p[:2] + p[2:]) / 2) / np.maximum(1, p[2:] - p[:2]))
    if ios < .35 or not inside:
        return 0
    return .5 * ios + .25 * inside + .25 * max(0, 1 - distance)


def associate(
    people,
    detections,
    names,
    convention,
    scopes=None,
    head_fraction=.55,
    minimum_score=.55,
    top_padding=0.0,
    status_agnostic_nms=False,
):
    if convention not in {'head', 'person'}:
        raise ValueError('Dataset box convention must be explicitly verified')
    # Match colors and status independently so one person can own both.
    for allowed, is_status in [(set(STATUSES), True), (COLORS, False)]:
        candidates = [d for d in detections if names[d.class_id] in allowed]
        if is_status and status_agnostic_nms:
            candidates = _dedupe_status_candidates(candidates)
        if not candidates or not people:
            continue
        scope = lambda d: (scopes or {}).get(names[d.class_id], convention if is_status else 'head')
        scores = np.array([
            [spatial_score(p.box, d.box, scope(d), head_fraction, top_padding) * d.confidence for d in candidates]
            for p in people
        ])
        for i, j in zip(*linear_sum_assignment(-scores)):
            d, p = candidates[j], people[i]
            geometry = spatial_score(p.box, d.box, scope(d), head_fraction, top_padding)
            if geometry < minimum_score:
                continue
            if is_status:
                p.status = STATUSES[names[d.class_id]]
                p.helmet_confidence = d.confidence
                p.association_confidence = geometry
                p.helmet_box = d.box.copy()
            else:
                p.color = names[d.class_id]
                p.color_box = d.box.copy()
    # Consistency guard: confident NONE (no helmet) should not carry a contradictory helmet color.
    for p in people:
        if p.status == 'NONE' and p.helmet_confidence >= 0.5:
            p.color = None
            p.color_box = None
    return people

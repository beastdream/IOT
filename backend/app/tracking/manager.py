import math
from types import SimpleNamespace
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ..schemas.types import Person


def _box_iou(a, b):
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, float(a[2] - a[0]) * float(a[3] - a[1]))
    area_b = max(1.0, float(b[2] - b[0]) * float(b[3] - b[1]))
    return inter / max(1.0, area_a + area_b - inter)


def _dedupe_person_rows(rows, iou_thresh):
    if len(rows) <= 1 or iou_thresh >= 1.0:
        return rows
    order = np.argsort(-rows[:, 4])
    kept = []
    for idx in order:
        box = rows[idx, :4]
        if all(_box_iou(box, rows[k, :4]) < iou_thresh for k in kept):
            kept.append(int(idx))
    return rows[kept]


def _scene_signature(image):
    """Fast 64x64 HSV 2D histogram + mean luminance for hard scene-cut detection."""
    if image is None or image.ndim != 3 or image.shape[2] < 3:
        return None
    small = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).astype(np.float32)
    total = float(hist.sum())
    if total > 1e-6:
        hist /= total
    gray_mean = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())
    return hist, gray_mean


def _is_scene_cut(prev_sig, curr_sig, hist_corr_thresh=0.60, mean_diff_thresh=28.0):
    if prev_sig is None or curr_sig is None:
        return False
    prev_hist, prev_mean = prev_sig
    curr_hist, curr_mean = curr_sig
    corr = float(cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_CORREL))
    mean_diff = abs(curr_mean - prev_mean)
    return corr < hist_corr_thresh or mean_diff > mean_diff_thresh


def _extract_descriptor(image, box):
    """4-zone descriptor combining HSV (H-S), CIE Lab (a-b), and Lightness (L).

    Including Lightness L cleanly separates achromatic clothing (white vs grey vs black shirts)
    that would otherwise look nearly identical in pure chroma space.
    """
    if image is None or image.ndim != 3 or image.shape[2] < 3:
        return None
    h_img, w_img = image.shape[:2]
    x1 = max(0, min(w_img, int(round(float(box[0])))))
    y1 = max(0, min(h_img, int(round(float(box[1])))))
    x2 = max(0, min(w_img, int(round(float(box[2])))))
    y2 = max(0, min(h_img, int(round(float(box[3])))))
    bw, bh = x2 - x1, y2 - y1
    if bw < 12 or bh < 18:
        return None
    # Trim 15% side margins to reduce background leakage while preserving body/clothing core.
    mx = int(bw * 0.15)
    cx1, cx2 = x1 + mx, max(x1 + mx + 4, x2 - mx)
    crop = image[y1:y2, cx1:cx2]
    if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 4:
        return None
    if crop.shape[0] > 128 or crop.shape[1] > 64:
        crop = cv2.resize(crop, (min(64, crop.shape[1]), min(128, crop.shape[0])), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    ch = crop.shape[0]
    # 4 vertical zones: head/helmet (0-22%), upper torso/chest (22-48%), lower torso/waist (48-72%), legs (72-100%).
    cuts = [0, max(1, int(ch * 0.22)), max(2, int(ch * 0.48)), max(3, int(ch * 0.72)), ch]
    zones = []
    for sy, ey in zip(cuts[:-1], cuts[1:]):
        if ey <= sy:
            zones.append((
                np.zeros((16, 8), dtype=np.float32),
                np.zeros((8, 8), dtype=np.float32),
                np.zeros((12,), dtype=np.float32),
            ))
            continue
        zh = hsv[sy:ey]
        zl = lab[sy:ey]
        hs = cv2.calcHist([zh], [0, 1], None, [16, 8], [0, 180, 0, 256]).astype(np.float32)
        ab = cv2.calcHist([zl], [1, 2], None, [8, 8], [0, 256, 0, 256]).astype(np.float32)
        ll = cv2.calcHist([zl], [0], None, [12], [0, 256]).reshape(-1).astype(np.float32)
        for arr in (hs, ab, ll):
            s = float(arr.sum())
            if s > 1e-6:
                arr /= s
        zones.append((hs, ab, ll))
    return tuple(zones)


def _blend_descriptor(old, new, alpha=0.2):
    if old is None:
        return new
    if new is None:
        return old
    blended = []
    for (o_hs, o_ab, o_l), (n_hs, n_ab, n_l) in zip(old, new):
        hs = (1.0 - alpha) * o_hs + alpha * n_hs
        ab = (1.0 - alpha) * o_ab + alpha * n_ab
        ll = (1.0 - alpha) * o_l + alpha * n_l
        for arr in (hs, ab, ll):
            s = float(arr.sum())
            if s > 1e-6:
                arr /= s
        blended.append((hs.astype(np.float32), ab.astype(np.float32), ll.astype(np.float32)))
    return tuple(blended)


def _zone_similarity(zone_a, zone_b):
    a_hs, a_ab, a_l = zone_a
    b_hs, b_ab, b_l = zone_b
    sim_hs = max(0.0, 1.0 - float(cv2.compareHist(a_hs, b_hs, cv2.HISTCMP_BHATTACHARYYA)))
    sim_ab = max(0.0, 1.0 - float(cv2.compareHist(a_ab, b_ab, cv2.HISTCMP_BHATTACHARYYA)))
    sim_l = max(0.0, 1.0 - float(cv2.compareHist(a_l, b_l, cv2.HISTCMP_BHATTACHARYYA)))
    return 0.40 * sim_hs + 0.35 * sim_ab + 0.25 * sim_l


def _descriptor_similarity(a, b):
    """Weighted Bhattacharyya similarity across head (0.12), chest (0.38), waist (0.28), legs (0.22)."""
    if a is None or b is None:
        return 0.0
    weights = (0.12, 0.38, 0.28, 0.22)
    total = sum(w * _zone_similarity(za, zb) for w, za, zb in zip(weights, a, b))
    return max(0.0, min(1.0, total))


def _torso_similarity(a, b):
    if a is None or b is None or len(a) < 3 or len(b) < 3:
        return 0.0
    return 0.58 * _zone_similarity(a[1], b[1]) + 0.42 * _zone_similarity(a[2], b[2])


def _profile_similarity(desc, profile):
    """Best match across EMA descriptor and multi-view prototype bank (front/side/back views)."""
    if desc is None or profile is None:
        return 0.0
    best = _descriptor_similarity(desc, profile.get('descriptor'))
    for proto in profile.get('prototypes', ()):
        sim = _descriptor_similarity(desc, proto)
        if sim > best:
            best = sim
    return best


def _profile_torso_similarity(desc, profile):
    if desc is None or profile is None:
        return 0.0
    best = _torso_similarity(desc, profile.get('descriptor'))
    for proto in profile.get('prototypes', ()):
        sim = _torso_similarity(desc, proto)
        if sim > best:
            best = sim
    return best


def _update_prototypes(profile, desc, max_prototypes=4):
    """Keep up to 4 diverse clean appearance views (front/side/back) without blurring them together."""
    if desc is None:
        return
    protos = profile.setdefault('prototypes', [])
    if not protos:
        protos.append(desc)
        return
    sims = [_descriptor_similarity(desc, p) for p in protos]
    best_idx = int(np.argmax(sims))
    best_sim = sims[best_idx]
    if best_sim >= 0.88:
        protos[best_idx] = _blend_descriptor(protos[best_idx], desc, alpha=0.15)
    elif len(protos) < max_prototypes and best_sim >= 0.50:
        protos.append(desc)
    elif best_sim >= 0.65:
        protos[best_idx] = _blend_descriptor(protos[best_idx], desc, alpha=0.20)


def _exited_border(profile, image_shape, margin_frac=0.04):
    """Return True if a disappearing person touched the left/right frame border (walked out of view)."""
    _, w_img = image_shape[:2]
    box = profile['box']
    mx = max(4.0, w_img * margin_frac)
    return float(box[0]) <= mx or float(box[2]) >= (w_img - mx)


def _infer_head_color(person_box, detections, color_map):
    if not color_map:
        return None
    px1, py1, px2, py2 = map(float, person_box)
    head_y2 = py1 + 0.55 * (py2 - py1)
    best_color = None
    best_conf = 0.45
    for d in detections:
        cname = color_map.get(d.class_id)
        if not cname or d.confidence < best_conf:
            continue
        cx = 0.5 * (float(d.box[0]) + float(d.box[2]))
        cy = 0.5 * (float(d.box[1]) + float(d.box[3]))
        if px1 <= cx <= px2 and max(0.0, py1 - 0.05 * (py2 - py1)) <= cy <= head_y2:
            best_conf = float(d.confidence)
            best_color = cname
    return best_color


class TrackingManager:
    """Person-only ByteTrack with strictly disjoint track states, monotonic IDs, scene-cut reset,
    4-zone L+chroma multi-prototype occlusion Re-ID, and crossing anti-swap verification.
    """

    def __init__(
        self,
        person_id,
        lost_seconds=2,
        *,
        reid_enabled=True,
        reid_memory_seconds=10.0,
        reid_threshold=0.80,
        person_dedupe_iou=0.75,
        start_id=1,
        color_map=None,
    ):
        self.person_id = person_id
        self.lost_seconds = lost_seconds
        self.reid_enabled = bool(reid_enabled)
        self.reid_memory_seconds = float(reid_memory_seconds)
        self.reid_threshold = float(reid_threshold)
        self.person_dedupe_iou = float(person_dedupe_iou)
        self.color_map = dict(color_map) if color_map else {}
        self.tracker = self._new_bytetracker()
        self.first_seen = {}
        self.next_stable_id = max(1, int(start_id))
        self.start_id = self.next_stable_id
        self.raw_to_stable = {}
        self.active_profiles = {}
        self.suspended_profiles = {}
        self.gallery = {}
        self.retired_ids = set()
        self.recent_overlap_pairs = {}  # (min_sid, max_sid) -> last_overlap_timestamp
        self.reidentified_count = 0
        self.swap_corrections = 0
        self.scene_cuts = 0
        self._last_scene_sig = None
        self._last_timestamp = None

    @staticmethod
    def _new_bytetracker():
        from ultralytics.trackers.byte_tracker import BYTETracker
        return BYTETracker(
            SimpleNamespace(
                track_high_thresh=0.45,
                track_low_thresh=0.1,
                new_track_thresh=0.50,
                track_buffer=40,
                match_thresh=0.82,
                fuse_score=True,
            )
        )

    def _allocate_id(self):
        sid = self.next_stable_id
        self.next_stable_id += 1
        return sid

    def _detach_raw_mappings(self, sid):
        for raw_id in [r for r, mapped in self.raw_to_stable.items() if mapped == sid]:
            del self.raw_to_stable[raw_id]

    def _retire_id(self, sid):
        if sid in self.active_profiles:
            return
        self.retired_ids.add(sid)
        self.gallery.pop(sid, None)
        self.suspended_profiles.pop(sid, None)
        self._detach_raw_mappings(sid)

    def _demote_to_gallery_or_retire(self, sid, prof, image_shape):
        if (
            self.reid_enabled
            and self.reid_memory_seconds > 0
            and prof.get('descriptor') is not None
            and not _exited_border(prof, image_shape)
        ):
            self.suspended_profiles.pop(sid, None)
            self.active_profiles.pop(sid, None)
            self.gallery[sid] = prof
        else:
            self._retire_id(sid)

    def _reset_association_for_scene_cut(self):
        """Clear ByteTrack & Re-ID state on a scene cut while strictly preserving next_stable_id."""
        for sid in list(self.active_profiles) + list(self.suspended_profiles) + list(self.gallery):
            self.retired_ids.add(sid)
        self.active_profiles.clear()
        self.suspended_profiles.clear()
        self.gallery.clear()
        self.raw_to_stable.clear()
        self.first_seen.clear()
        self.recent_overlap_pairs.clear()
        self.tracker = self._new_bytetracker()
        self.scene_cuts += 1

    def _prune_gallery(self, timestamp):
        if self.reid_memory_seconds <= 0:
            for sid in list(self.gallery):
                self._retire_id(sid)
            return
        expired = [
            sid for sid, prof in self.gallery.items()
            if timestamp - prof['last_seen'] > self.reid_memory_seconds or timestamp < prof['last_seen']
        ]
        for sid in expired:
            self._retire_id(sid)
        self.recent_overlap_pairs = {
            pair: ts for pair, ts in self.recent_overlap_pairs.items()
            if 0.0 <= timestamp - ts <= 2.5
        }

    def _match_candidates(self, unmapped, active_stable_ids, timestamp, image_shape):
        """Hungarian 1-to-1 Re-ID against both gallery and temporarily suspended ByteTrack profiles."""
        if not unmapped or not self.reid_enabled or self.reid_memory_seconds <= 0:
            return {}
        candidates = []
        for pool_name, pool in (('gallery', self.gallery), ('suspended', self.suspended_profiles)):
            for sid, prof in pool.items():
                if sid not in active_stable_ids and sid not in self.retired_ids and prof.get('descriptor') is not None:
                    candidates.append((sid, pool_name, prof))
        if not candidates:
            return {}
        h_img, w_img = image_shape[:2]
        diag = max(1.0, math.hypot(h_img, w_img))
        scores = np.full((len(unmapped), len(candidates)), -1.0, dtype=np.float64)
        for i, item in enumerate(unmapped):
            desc = item['descriptor']
            if desc is None:
                continue
            box = item['box']
            cx = 0.5 * (float(box[0]) + float(box[2]))
            cy = 0.5 * (float(box[1]) + float(box[3]))
            bw = max(1.0, float(box[2] - box[0]))
            bh = max(1.0, float(box[3] - box[1]))
            cand_color = item.get('color')
            for j, (_, _, prof) in enumerate(candidates):
                dt = max(0.0, timestamp - prof['last_seen'])
                if dt > self.reid_memory_seconds:
                    continue
                pw, ph = prof['size']
                if min(bh, ph) / max(bh, ph) < 0.48 or min(bw, pw) / max(bw, pw) < 0.42:
                    continue
                lx, ly = prof['center']
                vx, vy = prof['velocity']
                damped_dt = min(dt, 2.5) * 0.7
                pred_x, pred_y = lx + vx * damped_dt, ly + vy * damped_dt
                dist = min(math.hypot(cx - pred_x, cy - pred_y), math.hypot(cx - lx, cy - ly))
                max_dist = min(0.75, 0.20 + 0.12 * dt) * diag
                if dist > max_dist:
                    continue
                app_sim = _profile_similarity(desc, prof)
                color_adj = 0.0
                prof_color = prof.get('color')
                if cand_color and prof_color:
                    color_adj = 0.04 if cand_color == prof_color else -0.08
                effective_app = max(0.0, min(1.0, app_sim + color_adj))
                if effective_app < self.reid_threshold:
                    continue
                spatial_prox = max(0.0, 1.0 - dist / max(1.0, max_dist))
                scores[i, j] = 0.85 * effective_app + 0.15 * spatial_prox
        row_ind, col_ind = linear_sum_assignment(-scores)
        matched = {}
        for i, j in zip(row_ind, col_ind):
            if scores[i, j] >= self.reid_threshold:
                sid, pool_name, _ = candidates[j]
                matched[unmapped[i]['raw_id']] = (sid, pool_name)
        return matched

    def _correct_crossing_swaps(self, parsed, boxes, descriptors, timestamp):
        """Un-swap two active tracks if BYTETracker exchanged their IDs right after a crossing overlap."""
        if not self.reid_enabled or len(parsed) < 2:
            return
        # Record any currently overlapping pairs so we can verify them once they separate cleanly.
        for i in range(len(parsed)):
            raw_i = parsed[i][0]
            sid_i = self.raw_to_stable.get(raw_i)
            if sid_i is None:
                continue
            for j in range(i + 1, len(parsed)):
                raw_j = parsed[j][0]
                sid_j = self.raw_to_stable.get(raw_j)
                if sid_j is None or sid_i == sid_j:
                    continue
                if _box_iou(boxes[i], boxes[j]) >= 0.15:
                    pair = (min(sid_i, sid_j), max(sid_i, sid_j))
                    self.recent_overlap_pairs[pair] = timestamp

        # Check recently overlapping pairs that are now cleanly separated.
        for i in range(len(parsed)):
            raw_i, box_i, conf_i = parsed[i]
            sid_i = self.raw_to_stable.get(raw_i)
            desc_i = descriptors[i]
            if sid_i is None or desc_i is None or conf_i < 0.5:
                continue
            prof_i = self.active_profiles.get(sid_i)
            if not prof_i or prof_i.get('clean_frames', 0) < 2 or prof_i.get('descriptor') is None:
                continue
            for j in range(i + 1, len(parsed)):
                raw_j, box_j, conf_j = parsed[j]
                sid_j = self.raw_to_stable.get(raw_j)
                desc_j = descriptors[j]
                if sid_j is None or desc_j is None or conf_j < 0.5 or sid_i == sid_j:
                    continue
                pair = (min(sid_i, sid_j), max(sid_i, sid_j))
                if pair not in self.recent_overlap_pairs:
                    continue
                if _box_iou(box_i, box_j) >= 0.15:
                    continue
                prof_j = self.active_profiles.get(sid_j)
                if not prof_j or prof_j.get('clean_frames', 0) < 2 or prof_j.get('descriptor') is None:
                    continue
                keep_score = _profile_similarity(desc_i, prof_i) + _profile_similarity(desc_j, prof_j)
                swap_score = _profile_similarity(desc_i, prof_j) + _profile_similarity(desc_j, prof_i)
                if swap_score >= keep_score + 0.22 and _profile_similarity(desc_i, prof_j) >= 0.72 and _profile_similarity(desc_j, prof_i) >= 0.72:
                    self.raw_to_stable[raw_i] = sid_j
                    self.raw_to_stable[raw_j] = sid_i
                    self.swap_corrections += 1
                    self.recent_overlap_pairs.pop(pair, None)

    def update(self, detections, timestamp, fps, image_shape, image=None):
        from ultralytics.engine.results import Boxes
        # 1. Detect hard scene cuts before ByteTrack so a new scene never inherits old IDs via IoU.
        if image is not None:
            curr_sig = _scene_signature(image)
            if _is_scene_cut(self._last_scene_sig, curr_sig):
                self._reset_association_for_scene_cut()
            self._last_scene_sig = curr_sig

        # 2. Detect large time jumps and reset ByteTrack while keeping next_stable_id monotonic.
        if self._last_timestamp is not None:
            dt_frame = timestamp - self._last_timestamp
            if dt_frame < 0 or dt_frame > max(self.lost_seconds, 2.0):
                for sid in list(self.active_profiles):
                    self._demote_to_gallery_or_retire(sid, self.active_profiles.pop(sid), image_shape)
                for sid in list(self.suspended_profiles):
                    self._demote_to_gallery_or_retire(sid, self.suspended_profiles.pop(sid), image_shape)
                self.raw_to_stable.clear()
                self.tracker = self._new_bytetracker()
        self._last_timestamp = timestamp

        rows = np.array(
            [[*d.box, d.confidence, d.class_id] for d in detections if d.class_id == self.person_id],
            dtype=np.float32,
        ).reshape(-1, 6)
        rows = _dedupe_person_rows(rows, self.person_dedupe_iou)
        self.tracker.max_frames_lost = max(1, round(max(1, fps) * self.lost_seconds))
        tracks = self.tracker.update(Boxes(rows, image_shape))
        self._prune_gallery(timestamp)

        # 3. Clean up raw IDs purged by BYTETracker and transition their suspended profiles to gallery/retired.
        live_raw = {int(t.track_id) for t in self.tracker.tracked_stracks + self.tracker.lost_stracks}
        for raw_id in list(self.raw_to_stable):
            if raw_id not in live_raw:
                sid = self.raw_to_stable.pop(raw_id)
                if sid in self.suspended_profiles:
                    self._demote_to_gallery_or_retire(sid, self.suspended_profiles.pop(sid), image_shape)
                elif sid in self.active_profiles:
                    self._demote_to_gallery_or_retire(sid, self.active_profiles.pop(sid), image_shape)

        parsed = []
        boxes = []
        for row in tracks:
            box = row[:4].copy()
            parsed.append((int(row[4]), box, float(row[5])))
            boxes.append(box)

        descriptors = [_extract_descriptor(image, box) if (image is not None and self.reid_enabled) else None for box in boxes]
        inferred_colors = [_infer_head_color(box, detections, self.color_map) for box in boxes]

        # 4. Restore returning suspended profiles before crossing/hijack checks.
        for raw_id, _, _ in parsed:
            if raw_id in self.raw_to_stable:
                sid = self.raw_to_stable[raw_id]
                if sid in self.suspended_profiles:
                    self.active_profiles[sid] = self.suspended_profiles.pop(sid)
                self.gallery.pop(sid, None)

        # 5. Detect & reverse any ByteTrack crossing ID swap between two overlapping people.
        if image is not None:
            self._correct_crossing_swaps(parsed, boxes, descriptors, timestamp)

        # 6. Separate continuing tracks from new/hijacked raw tracks.
        active_stable_ids = set()
        unmapped = []
        for idx, (raw_id, box, conf) in enumerate(parsed):
            max_overlap = max((_box_iou(box, other) for j, other in enumerate(boxes) if j != idx), default=0.0)
            if raw_id in self.raw_to_stable:
                sid = self.raw_to_stable[raw_id]
                prev = self.active_profiles.get(sid)
                hijacked = False
                if (
                    image is not None
                    and self.reid_enabled
                    and prev is not None
                    and prev.get('descriptor') is not None
                    and prev.get('clean_frames', 0) >= 2
                    and descriptors[idx] is not None
                    and conf >= 0.5
                    and max_overlap < 0.25
                ):
                    bh = max(1.0, float(box[3] - box[1]))
                    ph = prev['size'][1]
                    if min(bh, ph) / max(bh, ph) >= 0.70:
                        sim = _profile_similarity(descriptors[idx], prev)
                        tsim = _profile_torso_similarity(descriptors[idx], prev)
                        dt_prev = max(0.0, timestamp - prev['last_seen'])
                        cx = 0.5 * (float(box[0]) + float(box[2]))
                        cy = 0.5 * (float(box[1]) + float(box[3]))
                        shift = math.hypot(cx - prev['center'][0], cy - prev['center'][1])
                        bw = max(1.0, float(box[2] - box[0]))
                        if sim < 0.25 and tsim < 0.25:
                            hijacked = True
                        elif sim < 0.45 and tsim < 0.48:
                            prev['mismatch_streak'] = prev.get('mismatch_streak', 0) + 1
                            if prev['mismatch_streak'] >= 2 or dt_prev >= 0.25 or shift > 0.25 * bw:
                                hijacked = True
                        else:
                            prev['mismatch_streak'] = 0
                if hijacked:
                    del self.raw_to_stable[raw_id]
                    unmapped.append({
                        'idx': idx,
                        'raw_id': raw_id,
                        'box': box,
                        'conf': conf,
                        'descriptor': descriptors[idx],
                        'color': inferred_colors[idx],
                    })
                else:
                    active_stable_ids.add(sid)
            else:
                unmapped.append({
                    'idx': idx,
                    'raw_id': raw_id,
                    'box': box,
                    'conf': conf,
                    'descriptor': descriptors[idx],
                    'color': inferred_colors[idx],
                })

        # 7. Move unseen active tracks to suspended_profiles (if still in ByteTrack lost) or gallery/retired.
        live_mapped_sids = set(self.raw_to_stable.values())
        for sid in list(self.active_profiles):
            if sid not in active_stable_ids:
                prof = self.active_profiles.pop(sid)
                if sid in live_mapped_sids:
                    self.suspended_profiles[sid] = prof
                else:
                    self._demote_to_gallery_or_retire(sid, prof, image_shape)

        # 8. Hungarian 1-to-1 Re-ID against gallery + suspended profiles.
        relinked = self._match_candidates(unmapped, active_stable_ids, timestamp, image_shape)
        for item in unmapped:
            raw_id = item['raw_id']
            if raw_id in relinked:
                sid, pool_name = relinked[raw_id]
                prof = (self.gallery if pool_name == 'gallery' else self.suspended_profiles).pop(sid)
                self._detach_raw_mappings(sid)
                prof['mismatch_streak'] = 0
                self.raw_to_stable[raw_id] = sid
                self.active_profiles[sid] = prof
                active_stable_ids.add(sid)
                self.reidentified_count += 1
            else:
                sid = self._allocate_id()
                self.raw_to_stable[raw_id] = sid
                active_stable_ids.add(sid)

        # 9. Build Person outputs and update active profiles & prototype bank.
        people = []
        for idx, (raw_id, box, conf) in enumerate(parsed):
            sid = self.raw_to_stable[raw_id]
            self.first_seen.setdefault(sid, timestamp)
            people.append(Person(sid, box, conf, first_seen=self.first_seen[sid], last_seen=timestamp))

            cx = 0.5 * (float(box[0]) + float(box[2]))
            cy = 0.5 * (float(box[1]) + float(box[3]))
            bw = max(1.0, float(box[2] - box[0]))
            bh = max(1.0, float(box[3] - box[1]))
            max_overlap = max((_box_iou(box, other) for j, other in enumerate(boxes) if j != idx), default=0.0)
            clean_appearance = conf >= 0.5 and max_overlap < 0.25 and descriptors[idx] is not None

            prev = self.active_profiles.get(sid)
            if prev is None:
                self.active_profiles[sid] = {
                    'box': box.copy(),
                    'center': (cx, cy),
                    'velocity': (0.0, 0.0),
                    'size': (bw, bh),
                    'last_seen': timestamp,
                    'first_seen': self.first_seen[sid],
                    'descriptor': descriptors[idx] if clean_appearance else None,
                    'prototypes': [descriptors[idx]] if clean_appearance else [],
                    'clean_frames': 1 if clean_appearance else 0,
                    'mismatch_streak': 0,
                    'color': inferred_colors[idx],
                }
            else:
                dt = timestamp - prev['last_seen']
                if 0.0 < dt <= 2.0:
                    vx = (cx - prev['center'][0]) / dt
                    vy = (cy - prev['center'][1]) / dt
                    pvx, pvy = prev['velocity']
                    velocity = (0.6 * pvx + 0.4 * vx, 0.6 * pvy + 0.4 * vy)
                else:
                    velocity = (0.0, 0.0)
                prev['box'] = box.copy()
                prev['center'] = (cx, cy)
                prev['velocity'] = velocity
                prev['size'] = (bw, bh)
                prev['last_seen'] = timestamp
                if inferred_colors[idx]:
                    prev['color'] = inferred_colors[idx]
                if clean_appearance:
                    prev['descriptor'] = _blend_descriptor(prev.get('descriptor'), descriptors[idx], alpha=0.2)
                    _update_prototypes(prev, descriptors[idx])
                    prev['clean_frames'] = prev.get('clean_frames', 0) + 1

        retained = set(self.active_profiles) | set(self.suspended_profiles) | set(self.gallery) | set(self.raw_to_stable.values())
        self.first_seen = {k: v for k, v in self.first_seen.items() if k in retained}
        return people

    def observe_colors(self, people):
        for p in people:
            if p.color and p.track_id in self.active_profiles:
                self.active_profiles[p.track_id]['color'] = p.color

    def stats(self):
        return {
            'active_tracks': len(self.active_profiles),
            'suspended_tracks': len(self.suspended_profiles),
            'gallery_size': len(self.gallery),
            'total_unique_ids': self.next_stable_id - self.start_id,
            'next_track_id': self.next_stable_id,
            'retired_ids': len(self.retired_ids),
            'reidentified_count': self.reidentified_count,
            'swap_corrections': self.swap_corrections,
            'scene_cuts': self.scene_cuts,
            'reid_enabled': self.reid_enabled,
        }

from dataclasses import dataclass
from uuid import uuid4

MERGEABLE_CLOSE_REASONS = frozenset({'lost', 'evidence_gap', 'camera_frozen'})


@dataclass
class TrackState:
    state: str = 'UNKNOWN'
    violation_type: str | None = None
    started: float | None = None
    confirmed: float | None = None
    last_seen: float = 0.0
    last_evidence_seen: float | None = None
    event_id: str | None = None
    last_alert: float = 0.0
    last_progress: float = 0.0
    unknown_streak: int = 0
    prior_duration: float = 0.0
    reentry_count: int = 0

    def active_duration(self, timestamp: float) -> float:
        if self.started is None:
            return 0.0
        ref = self.last_evidence_seen if self.last_evidence_seen is not None else timestamp
        return self.prior_duration + max(0.0, ref - self.started)


class ViolationMachine:
    def __init__(self, settings, progress_interval: float = 5.0):
        self.settings = settings
        self.progress_interval = float(progress_interval)
        self.tracks: dict[int, TrackState] = {}
        # Recently closed episodes eligible for same-track re-entry merge (prevents duplicate Telegram alerts).
        self.recent_closed: dict[int, dict] = {}
        self.reentry_merges: int = 0

    def _merge_window(self) -> float:
        return max(0.0, float(getattr(self.settings, 'reentry_merge_seconds', 0.0) or 0.0))

    def _prune_recent(self, timestamp: float):
        window = self._merge_window()
        if window <= 0.0:
            self.recent_closed.clear()
            return
        expired = [
            tid for tid, rec in self.recent_closed.items()
            if timestamp < rec['ended_at'] or (timestamp - rec['ended_at']) > window
        ]
        for tid in expired:
            del self.recent_closed[tid]

    def _record_closed_for_merge(self, tid: int, s: TrackState, event: dict, reason: str):
        window = self._merge_window()
        if window <= 0.0 or reason not in MERGEABLE_CLOSE_REASONS or not event.get('id'):
            self.recent_closed.pop(tid, None)
            return
        self.recent_closed[tid] = {
            'event_id': event['id'],
            'violation_type': s.violation_type,
            'ended_at': event['ended'],
            'accumulated_duration': event['duration'],
            'last_alert': s.last_alert,
            'reason': reason,
            'reentry_count': s.reentry_count,
        }

    def update(self, tid, timestamp, status):
        self._prune_recent(timestamp)
        s = self.tracks.setdefault(tid, TrackState(last_seen=timestamp))
        changes = []
        previous_seen = s.last_seen
        retrograde = timestamp < previous_seen
        gap = retrograde or (timestamp - previous_seen > self.settings.max_observation_gap)
        s.last_seen = timestamp

        if gap and s.event_id:
            end_ts = s.last_evidence_seen if s.last_evidence_seen is not None else previous_seen
            reason = 'timestamp_reset' if retrograde else 'evidence_gap'
            changes.append(self._finish(tid, s, end_ts, reason))
            s.state = 'UNKNOWN'
        if gap and s.state == 'PENDING_VIOLATION':
            self._clear_pending(s)

        if status in {'WRONG', 'NONE'}:
            s.unknown_streak = 0
            if s.event_id and s.violation_type != status:
                end_ts = s.last_evidence_seen if s.last_evidence_seen is not None else timestamp
                changes.append(self._finish(tid, s, max(end_ts, timestamp), 'type_changed'))
            if s.event_id:
                s.state = 'ACTIVE_VIOLATION'
                s.last_evidence_seen = timestamp
                total_dur = s.active_duration(timestamp)
                if self.settings.reminders_enabled and timestamp - s.last_alert >= self.settings.cooldown_seconds:
                    s.last_alert = timestamp
                    s.last_progress = timestamp
                    changes.append(dict(
                        action='reminder',
                        id=s.event_id,
                        duration=total_dur,
                        source_timestamp=timestamp,
                    ))
                elif self.progress_interval > 0 and timestamp - s.last_progress >= self.progress_interval:
                    s.last_progress = timestamp
                    changes.append(dict(
                        action='progress',
                        id=s.event_id,
                        duration=total_dur,
                        source_timestamp=timestamp,
                    ))
                return changes
            if s.state != 'PENDING_VIOLATION' or s.violation_type != status:
                s.state = 'PENDING_VIOLATION'
                s.violation_type = status
                s.started = timestamp
                s.last_evidence_seen = timestamp
            else:
                s.last_evidence_seen = timestamp
                if timestamp - s.started + 1e-9 >= self.settings.confirmation_seconds:
                    recent = self.recent_closed.get(tid)
                    window = self._merge_window()
                    can_merge = (
                        recent is not None
                        and window > 0.0
                        and recent['violation_type'] == status
                        and 0.0 <= (timestamp - recent['ended_at']) <= window
                    )
                    if can_merge:
                        self.recent_closed.pop(tid, None)
                        s.state = 'ACTIVE_VIOLATION'
                        s.event_id = recent['event_id']
                        s.confirmed = timestamp
                        s.last_alert = recent['last_alert']
                        s.last_progress = timestamp
                        s.prior_duration = recent['accumulated_duration']
                        s.reentry_count = recent['reentry_count'] + 1
                        self.reentry_merges += 1
                        changes.append(dict(
                            action='reopened',
                            id=s.event_id,
                            track_id=tid,
                            violation_type=status,
                            duration=s.active_duration(timestamp),
                            source_timestamp=timestamp,
                            reentry_count=s.reentry_count,
                            reason=None,
                            ended=None,
                        ))
                    else:
                        self.recent_closed.pop(tid, None)
                        s.state = 'CONFIRMED_VIOLATION'
                        s.event_id = str(uuid4())
                        s.confirmed = timestamp
                        s.last_alert = timestamp
                        s.last_progress = timestamp
                        s.prior_duration = 0.0
                        s.reentry_count = 0
                        changes.append(dict(
                            action='created',
                            id=s.event_id,
                            track_id=tid,
                            violation_type=status,
                            started=s.started,
                            confirmed=timestamp,
                            duration=max(0.0, timestamp - s.started),
                        ))
        elif status == 'CORRECT':
            # Explicit compliance clears any recent occlusion merge candidate so later re-offence is a new event.
            self.recent_closed.pop(tid, None)
            if s.event_id:
                changes.append(self._finish(tid, s, timestamp, 'resolved'))
            else:
                self._clear_pending(s)
            s.state = 'RESOLVED' if changes else 'NORMAL'
        else:
            # UNKNOWN: never invent violation duration during missing evidence.
            if s.event_id:
                evidence_ref = s.last_evidence_seen if s.last_evidence_seen is not None else previous_seen
                if timestamp - evidence_ref > self.settings.max_observation_gap:
                    changes.append(self._finish(tid, s, evidence_ref, 'evidence_gap'))
                    s.state = 'UNKNOWN'
                else:
                    s.state = 'ACTIVE_VIOLATION'
            elif s.state == 'PENDING_VIOLATION':
                s.unknown_streak += 1
                brief_limit = int(getattr(self.settings, 'brief_occlusion_frames', 0) or 0)
                within_gap = (
                    s.last_evidence_seen is not None
                    and timestamp - s.last_evidence_seen <= self.settings.max_observation_gap
                )
                if not (brief_limit > 0 and s.unknown_streak <= brief_limit and within_gap):
                    self._clear_pending(s)
            else:
                s.state = 'UNKNOWN'
                s.started = None
        return changes

    @staticmethod
    def _clear_pending(s: TrackState):
        s.state = 'UNKNOWN'
        s.started = None
        s.violation_type = None
        s.last_evidence_seen = None
        s.unknown_streak = 0
        s.prior_duration = 0.0
        s.reentry_count = 0

    def _finish(self, tid: int, s: TrackState, timestamp: float, reason: str):
        segment = max(0.0, timestamp - s.started) if s.started is not None else 0.0
        total_duration = s.prior_duration + segment
        event = dict(
            action='ended',
            id=s.event_id,
            ended=timestamp,
            duration=total_duration,
            reason=reason,
        )
        self._record_closed_for_merge(tid, s, event, reason)
        s.event_id = None
        s.started = None
        s.confirmed = None
        s.violation_type = None
        s.last_evidence_seen = None
        s.last_progress = 0.0
        s.unknown_streak = 0
        s.prior_duration = 0.0
        s.reentry_count = 0
        return event

    def suspend_all(self, reason: str = 'evidence_gap'):
        """Close any active violation at its last durable evidence and reset pending tracks (e.g. frozen camera/gap)."""
        changes = []
        for tid, s in self.tracks.items():
            if s.event_id:
                end_ts = s.last_evidence_seen if s.last_evidence_seen is not None else s.last_seen
                changes.append(self._finish(tid, s, end_ts, reason))
                s.state = 'UNKNOWN'
            else:
                self._clear_pending(s)
        return changes

    def expire(self, seen, timestamp):
        self._prune_recent(timestamp)
        changes = []
        for tid, s in list(self.tracks.items()):
            if tid not in seen and timestamp - s.last_seen > self.settings.lost_seconds:
                if s.event_id:
                    end_ts = s.last_evidence_seen if s.last_evidence_seen is not None else s.last_seen
                    changes.append(self._finish(tid, s, end_ts, 'lost'))
                s.state = 'LOST'
                del self.tracks[tid]
        return changes

    def close(self):
        changes = []
        for tid, s in self.tracks.items():
            if s.event_id:
                end_ts = s.last_evidence_seen if s.last_evidence_seen is not None else s.last_seen
                changes.append(self._finish(tid, s, end_ts, 'session_ended'))
        self.tracks.clear()
        self.recent_closed.clear()
        return changes

    def stats(self):
        return {
            'reentry_merges': self.reentry_merges,
            'merge_candidates': len(self.recent_closed),
            'reentry_merge_seconds': self._merge_window(),
        }

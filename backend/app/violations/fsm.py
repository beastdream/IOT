from dataclasses import dataclass
from uuid import uuid4

@dataclass
class TrackState:
    state: str='UNKNOWN'
    violation_type: str | None=None
    started: float | None=None
    confirmed: float | None=None
    last_seen: float=0
    event_id: str | None=None
    last_alert: float=0

class ViolationMachine:
    def __init__(self,settings):
        self.settings=settings
        self.tracks={}

    def update(self,tid,timestamp,status):
        s=self.tracks.setdefault(tid,TrackState(last_seen=timestamp))
        changes=[]
        previous_seen=s.last_seen
        gap=timestamp-s.last_seen > self.settings.max_observation_gap
        s.last_seen=timestamp
        if gap and s.event_id:
            changes.append(self._finish(s,previous_seen,'evidence_gap'))
            s.state='UNKNOWN'
        if gap and s.state=='PENDING_VIOLATION':
            s.started=None
            s.state='UNKNOWN'
        if status in {'WRONG','NONE'}:
            if s.event_id and s.violation_type!=status:
                changes.append(self._finish(s,timestamp,'type_changed'))
            if s.event_id:
                s.state='ACTIVE_VIOLATION'
                if self.settings.reminders_enabled and timestamp-s.last_alert >= self.settings.cooldown_seconds:
                    s.last_alert=timestamp
                    changes.append(dict(action='reminder',id=s.event_id,duration=timestamp-s.started,source_timestamp=timestamp))
                return changes
            if s.state!='PENDING_VIOLATION' or s.violation_type!=status:
                s.state='PENDING_VIOLATION'
                s.violation_type=status
                s.started=timestamp
            elif timestamp-s.started >= self.settings.confirmation_seconds:
                s.state='CONFIRMED_VIOLATION'
                s.event_id=str(uuid4())
                s.confirmed=timestamp
                s.last_alert=timestamp
                changes.append(dict(action='created',id=s.event_id,track_id=tid,violation_type=status,
                                    started=s.started,confirmed=timestamp,duration=timestamp-s.started))
        elif status=='CORRECT':
            if s.event_id: changes.append(self._finish(s,timestamp,'resolved'))
            s.state='RESOLVED' if changes else 'NORMAL'
            s.started=None
        else:
            # UNKNOWN suspends evidence. Existing event remains open until resolved/lost.
            s.state='UNKNOWN'
            if not s.event_id: s.started=None
        return changes

    def _finish(self,s,timestamp,reason):
        event=dict(action='ended',id=s.event_id,ended=timestamp,duration=max(0,timestamp-s.started),reason=reason)
        s.event_id=None
        s.started=None
        return event

    def expire(self,seen,timestamp):
        changes=[]
        for tid,s in list(self.tracks.items()):
            if tid not in seen and timestamp-s.last_seen > self.settings.lost_seconds:
                if s.event_id: changes.append(self._finish(s,s.last_seen,'lost'))
                s.state='LOST'
                del self.tracks[tid]
        return changes

    def close(self):
        changes=[]
        for s in self.tracks.values():
            if s.event_id: changes.append(self._finish(s,s.last_seen,'session_ended'))
        self.tracks.clear()
        return changes

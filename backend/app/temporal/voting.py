from collections import deque

class TemporalVoting:
    def __init__(self,settings):
        self.settings=settings
        self.observations={}

    def update(self,track_id,timestamp,status,confidence):
        s=self.settings
        history=self.observations.setdefault(track_id,deque(maxlen=1200))
        if history and (timestamp < history[-1][0] or timestamp-history[-1][0] > s.max_observation_gap):
            history.clear()
        threshold={'WRONG':s.wrong_threshold,'NONE':s.none_threshold,'CORRECT':s.correct_threshold}.get(status,1)
        if confidence < threshold: status='UNKNOWN'
        history.append((timestamp,status,confidence))
        while history and timestamp-history[0][0] > s.temporal_window: history.popleft()
        # Unknown current evidence cannot sustain a pending violation from old votes.
        if status=='UNKNOWN': return 'UNKNOWN'
        valid=[o for o in history if o[1]!='UNKNOWN']
        if len(valid) < s.min_observations: return 'UNKNOWN'
        weights={label:sum(o[2] for o in valid if o[1]==label) for label in ('CORRECT','NONE','WRONG')}
        winner=max(weights,key=weights.get)
        total=sum(weights.values())
        return winner if total and weights[winner]/total >= s.voting_threshold else 'UNKNOWN'

    def prune(self,active):
        self.observations={k:v for k,v in self.observations.items() if k in active}

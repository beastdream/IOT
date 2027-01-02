import json
import sqlite3
import threading
import time
from datetime import datetime,timezone
from uuid import uuid4

from ..core.evidence import new_supabase_path, supabase_path

def utc(): return datetime.now(timezone.utc).isoformat()


def _paginate_meta(total, page, limit):
    limit = max(1, int(limit))
    total_pages = max(1, (int(total) + limit - 1) // limit)
    page = max(1, min(int(page), total_pages))
    return page, limit, total_pages

class Store:
    def __init__(self,path):
        self.lock=threading.RLock()
        self.db=sqlite3.connect(str(path),check_same_thread=False)
        self.db.row_factory=sqlite3.Row
        self.db.executescript('''
        PRAGMA journal_mode=WAL;
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, session_id TEXT NOT NULL,
          track_id INTEGER, violation_type TEXT, mode TEXT, created_at TEXT, payload TEXT, acknowledged INTEGER DEFAULT 0,
          false_alarm INTEGER DEFAULT 0);
        CREATE INDEX IF NOT EXISTS events_date ON events(created_at);
        CREATE TABLE IF NOT EXISTS outbox(event_id TEXT REFERENCES events(id) ON DELETE CASCADE, destination TEXT,
          state TEXT, attempts INTEGER DEFAULT 0, next_attempt REAL DEFAULT 0, last_error TEXT,
          PRIMARY KEY(event_id,destination));
        CREATE TABLE IF NOT EXISTS delivery_logs(id INTEGER PRIMARY KEY, event_id TEXT, destination TEXT,
          state TEXT, at TEXT, error TEXT);
        CREATE TABLE IF NOT EXISTS cameras(id TEXT PRIMARY KEY,payload TEXT);
        CREATE TABLE IF NOT EXISTS logs(id INTEGER PRIMARY KEY,level TEXT,message TEXT,at TEXT);
        CREATE TABLE IF NOT EXISTS benchmark_runs(id TEXT PRIMARY KEY,payload TEXT,at TEXT);
        CREATE TABLE IF NOT EXISTS track_counters(camera_id TEXT PRIMARY KEY,next_id INTEGER NOT NULL);
        ''')
        # Workers may have been interrupted after claiming a delivery.
        self.db.execute("UPDATE outbox SET state='RETRYING' WHERE state='PROCESSING'")
        self.db.commit()
        # A prior process cannot still observe its tracks. Close only at last durable evidence,
        # never at restart wall time (which would invent downtime violation duration).
        rows=self.db.execute("SELECT id,payload FROM events WHERE json_extract(payload,'$.reason') IS NULL").fetchall()
        for row in rows:
            event=json.loads(row['payload'])
            self.update_event(row['id'],{'reason':'application_restarted','ended':event.get('source_timestamp',event.get('confirmed')),
                                        'recovered_at':utc()})

    def persist(self,event,destinations):
        event=dict(event,revision=1)
        if event.get('evidence', {}).get('external') and not event.get('supabase_storage_path'):
            event['supabase_storage_path'] = new_supabase_path(event)
        with self.lock,self.db:
            inserted=self.db.execute('INSERT OR IGNORE INTO events(id,camera_id,session_id,track_id,violation_type,mode,created_at,payload) VALUES(?,?,?,?,?,?,?,?)',
                (event['id'],event['camera_id'],event['session_id'],event['track_id'],event['violation_type'],event['mode'],event['created_at'],json.dumps(event))).rowcount
            if inserted:
                self.db.executemany("INSERT INTO outbox(event_id,destination,state) VALUES(?,?,'PENDING')",[(event['id'],d) for d in destinations])
            return bool(inserted)

    def update_event(self,event_id,changes):
        with self.lock,self.db:
            row=self.db.execute('SELECT payload FROM events WHERE id=?',(event_id,)).fetchone()
            if row:
                event=json.loads(row[0]); event.update(changes); event['revision']=event.get('revision',1)+1
                self.db.execute('UPDATE events SET payload=? WHERE id=?',(json.dumps(event),event_id))
                self.db.execute("UPDATE outbox SET state='PENDING',attempts=0,next_attempt=0 WHERE event_id=? AND destination='supabase' AND state='SUCCESS'",(event_id,))

    def list_events(self,page=1,limit=25,camera=None,kind=None,mode=None,search=None,start=None,end=None):
        clauses,params=[],[]
        for column,value in [('camera_id',camera),('violation_type',kind),('mode',mode)]:
            if value: clauses.append(column+'=?'); params.append(value)
        if search: clauses.append('(id LIKE ? OR CAST(track_id AS TEXT) LIKE ?)'); params.extend(['%'+search+'%']*2)
        if start: clauses.append('created_at>=?'); params.append(start)
        if end: clauses.append('created_at<=?'); params.append(end)
        where=' WHERE '+' AND '.join(clauses) if clauses else ''
        with self.lock:
            total=self.db.execute('SELECT COUNT(*) FROM events'+where,params).fetchone()[0]
            page,limit,total_pages=_paginate_meta(total,page,limit)
            rows=self.db.execute('SELECT * FROM events'+where+' ORDER BY created_at DESC LIMIT ? OFFSET ?',(*params,limit,(page-1)*limit)).fetchall()
            return dict(
                total=total,
                page=page,
                limit=limit,
                total_pages=total_pages,
                has_prev=page>1,
                has_next=page<total_pages,
                items=[self._event(r) for r in rows],
            )

    def _event(self,row):
        event=json.loads(row['payload'])
        event.update(acknowledged=bool(row['acknowledged']),false_alarm=bool(row['false_alarm']))
        if event.get('evidence', {}).get('external'):
            event['supabase_storage_path'] = supabase_path(event)
        event['deliveries']=[dict(r) for r in self.db.execute('SELECT destination,state,attempts,last_error FROM outbox WHERE event_id=?',(row['id'],))]
        return event

    def get_event(self,event_id):
        with self.lock:
            row=self.db.execute('SELECT * FROM events WHERE id=?',(event_id,)).fetchone()
            return self._event(row) if row else None

    def acknowledge(self,event_id,false_alarm=False):
        with self.lock,self.db:
            updated=self.db.execute('UPDATE events SET acknowledged=1,false_alarm=? WHERE id=?',(int(false_alarm),event_id)).rowcount
            if updated: self.update_event(event_id,{'acknowledged':True,'false_alarm':bool(false_alarm)})
            return updated

    def claim(self,destination):
        with self.lock,self.db:
            row=self.db.execute("SELECT event_id,attempts FROM outbox WHERE destination=? AND state IN ('PENDING','RETRYING','FAILED') AND next_attempt<=? ORDER BY next_attempt LIMIT 1",(destination,time.time())).fetchone()
            if not row: return None
            self.db.execute("UPDATE outbox SET state='PROCESSING',attempts=attempts+1 WHERE event_id=? AND destination=?",(row[0],destination))
            return self.get_event(row[0]),row[1]+1

    def delivered(self,event_id,destination,success,attempt,error=None,retry_after=None,revision=None):
        state='SUCCESS' if success else ('DEAD_LETTER' if attempt>=8 else 'RETRYING')
        due=time.time()+max(retry_after or 0,min(3600,2**attempt))
        with self.lock,self.db:
            if success and destination=='supabase' and revision is not None:
                row=self.db.execute('SELECT payload FROM events WHERE id=?',(event_id,)).fetchone()
                if row and json.loads(row[0]).get('revision',1)>revision:
                    state='PENDING'; due=0
            self.db.execute('UPDATE outbox SET state=?,next_attempt=?,last_error=? WHERE event_id=? AND destination=?',(state,due,error,event_id,destination))
            self.db.execute('INSERT INTO delivery_logs(event_id,destination,state,at,error) VALUES(?,?,?,?,?)',(event_id,destination,state,utc(),error))

    def enqueue_supabase(self, event_id):
        """Queue a previously saved event once, without changing any Telegram deliveries."""
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO outbox(event_id,destination,state) VALUES(?,'supabase','PENDING')",
                (event_id,),
            )
            return self.db.execute(
                "SELECT state FROM outbox WHERE event_id=? AND destination='supabase'", (event_id,)
            ).fetchone()['state']

    def retry(self,event_id):
        with self.lock,self.db:
            return self.db.execute("UPDATE outbox SET state='PENDING',attempts=0,next_attempt=0 WHERE event_id=? AND state IN ('FAILED','RETRYING','DEAD_LETTER')",(event_id,)).rowcount

    def reminder(self,event_id):
        with self.lock,self.db:
            self.db.execute("UPDATE outbox SET state='PENDING',attempts=0,next_attempt=0 WHERE event_id=? AND state='SUCCESS' AND destination='telegram'",(event_id,))

    def cameras(self):
        with self.lock: return [json.loads(r[0]) for r in self.db.execute('SELECT payload FROM cameras')]

    def list_cameras(self, page=1, limit=10, search=None):
        items = self.cameras()
        if search:
            needle = search.strip().lower()
            items = [
                c for c in items
                if needle in str(c.get('name', '')).lower()
                or needle in str(c.get('location', '')).lower()
                or needle in str(c.get('kind', '')).lower()
            ]
        total = len(items)
        page, limit, total_pages = _paginate_meta(total, page, limit)
        start = (page - 1) * limit
        return dict(
            total=total,
            page=page,
            limit=limit,
            total_pages=total_pages,
            has_prev=page > 1,
            has_next=page < total_pages,
            items=items[start:start + limit],
        )

    def camera(self,camera_id): return next((c for c in self.cameras() if c['id']==camera_id),None)

    def save_camera(self,payload):
        payload=dict(payload,id=payload.get('id') or str(uuid4()))
        with self.lock,self.db: self.db.execute('INSERT OR REPLACE INTO cameras VALUES(?,?)',(payload['id'],json.dumps(payload)))
        return payload

    def delete_camera(self,camera_id):
        with self.lock,self.db:
            self.db.execute('DELETE FROM cameras WHERE id=?',(camera_id,))
            self.db.execute('DELETE FROM track_counters WHERE camera_id=?',(camera_id,))

    def get_next_track_id(self,camera_id):
        with self.lock:
            row=self.db.execute('SELECT next_id FROM track_counters WHERE camera_id=?',(camera_id,)).fetchone()
            return max(1,int(row[0])) if row else 1

    def set_next_track_id(self,camera_id,next_id):
        value=max(1,int(next_id))
        with self.lock,self.db:
            self.db.execute(
                'INSERT INTO track_counters(camera_id,next_id) VALUES(?,?) '
                'ON CONFLICT(camera_id) DO UPDATE SET next_id=MAX(track_counters.next_id,excluded.next_id)',
                (camera_id,value),
            )

    def reset_track_id(self,camera_id):
        with self.lock,self.db:
            self.db.execute('DELETE FROM track_counters WHERE camera_id=?',(camera_id,))

    def log(self,level,message):
        with self.lock,self.db:
            self.db.execute('INSERT INTO logs(level,message,at) VALUES(?,?,?)',(level,message,utc()))
            self.db.execute('DELETE FROM logs WHERE id NOT IN (SELECT id FROM logs ORDER BY id DESC LIMIT 5000)')

    def logs(self,level=None):
        with self.lock:
            if level: return [dict(r) for r in self.db.execute('SELECT * FROM logs WHERE level=? ORDER BY id DESC LIMIT 200',(level,))]
            return [dict(r) for r in self.db.execute('SELECT * FROM logs ORDER BY id DESC LIMIT 200')]

    def list_logs(self, level=None, search=None, page=1, limit=25):
        clauses, params = [], []
        if level:
            clauses.append('level=?')
            params.append(level)
        if search:
            clauses.append('message LIKE ?')
            params.append('%' + search.strip() + '%')
        where = ' WHERE ' + ' AND '.join(clauses) if clauses else ''
        with self.lock:
            total = self.db.execute('SELECT COUNT(*) FROM logs' + where, params).fetchone()[0]
            page, limit, total_pages = _paginate_meta(total, page, limit)
            rows = self.db.execute(
                'SELECT * FROM logs' + where + ' ORDER BY id DESC LIMIT ? OFFSET ?',
                (*params, limit, (page - 1) * limit),
            ).fetchall()
            return dict(
                total=total,
                page=page,
                limit=limit,
                total_pages=total_pages,
                has_prev=page > 1,
                has_next=page < total_pages,
                items=[dict(r) for r in rows],
            )

    def benchmark(self,result):
        with self.lock,self.db: self.db.execute('INSERT INTO benchmark_runs VALUES(?,?,?)',(result['id'],json.dumps(result),utc()))

    def benchmarks(self):
        with self.lock: return [json.loads(r[0]) for r in self.db.execute('SELECT payload FROM benchmark_runs ORDER BY at DESC LIMIT 100')]

    def list_benchmarks(self, page=1, limit=10):
        with self.lock:
            total = self.db.execute('SELECT COUNT(*) FROM benchmark_runs').fetchone()[0]
            page, limit, total_pages = _paginate_meta(total, page, limit)
            rows = self.db.execute(
                'SELECT payload FROM benchmark_runs ORDER BY at DESC LIMIT ? OFFSET ?',
                (limit, (page - 1) * limit),
            ).fetchall()
            return dict(
                total=total,
                page=page,
                limit=limit,
                total_pages=total_pages,
                has_prev=page > 1,
                has_next=page < total_pages,
                items=[json.loads(r[0]) for r in rows],
            )

    def retention_candidates(self,cutoff):
        with self.lock:
            return [dict(r) for r in self.db.execute("SELECT id,payload FROM events WHERE created_at<? AND json_extract(payload,'$.reason') IS NOT NULL AND NOT EXISTS (SELECT 1 FROM outbox WHERE outbox.event_id=events.id AND state!='SUCCESS')",(cutoff,))]

    def violation_summary(self,mode='LIVE'):
        with self.lock:
            total=self.db.execute('SELECT count(*) FROM events WHERE mode=?',(mode,)).fetchone()[0]
            rows=self.db.execute("SELECT substr(created_at,1,10) AS day,violation_type,count(*) AS count FROM events WHERE mode=? GROUP BY day,violation_type ORDER BY day DESC LIMIT 60",(mode,)).fetchall()
            grouped={}
            for row in rows:
                grouped.setdefault(row['day'],{'day':row['day'],'NONE':0,'WRONG':0})[row['violation_type']]=row['count']
            return dict(mode=mode,total=total,history=[grouped[k] for k in sorted(grouped)])

    def purge_event(self,event_id):
        with self.lock,self.db:
            self.db.execute('DELETE FROM delivery_logs WHERE event_id=?',(event_id,))
            self.db.execute('DELETE FROM events WHERE id=?',(event_id,))

    def close(self):
        with self.lock: self.db.close()

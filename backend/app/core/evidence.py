from datetime import datetime, timedelta, timezone

VIETNAM = timezone(timedelta(hours=7))


def new_supabase_path(event):
    # Group violations by local confirmation time, independent of retries.
    created = datetime.fromisoformat(event['created_at']).astimezone(VIETNAM)
    return f"evidence/{created:%Y/%m/%d/%H-%M-%S}/{event['id']}/external.jpg"


def supabase_path(event):
    # Older events retain their stored object name or the original UUID-only path.
    return event.get('supabase_storage_path') or event.get('evidence', {}).get('external')

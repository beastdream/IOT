from datetime import datetime, timedelta, timezone

VIETNAM = timezone(timedelta(hours=7))


def new_supabase_path(event):
    # Use the confirmation time, so retries and later edits target the same object.
    created = datetime.fromisoformat(event['created_at']).astimezone(VIETNAM)
    return f"evidence/{created:%Y-%m-%d_%H-%M-%S}_{event['id']}/external.jpg"


def supabase_path(event):
    # Events persisted before dated folders used the local relative path in Storage.
    return event.get('supabase_storage_path') or event.get('evidence', {}).get('external')

import os
import secrets
import threading
import time

DEFAULT_ADMIN_USERNAME = 'Admin'
DEFAULT_ADMIN_PASSWORD = 'Admin@123456'
SESSION_TTL_SECONDS = 28800


def admin_credentials() -> tuple[str, str]:
    username = os.getenv('SHSMS_ADMIN_USERNAME') or DEFAULT_ADMIN_USERNAME
    password = os.getenv('SHSMS_ADMIN_PASSWORD') or DEFAULT_ADMIN_PASSWORD
    return username, password


def secure_match(expected: str, provided: str) -> bool:
    return secrets.compare_digest(expected.encode('utf-8'), provided.encode('utf-8'))


def verify_admin_credentials(username: str, password: str) -> bool:
    expected_user, expected_pass = admin_credentials()
    user_ok = secure_match(expected_user, username)
    pass_ok = secure_match(expected_pass, password)
    return user_ok and pass_ok


class SessionStore:
    def __init__(self, ttl_seconds: int = SESSION_TTL_SECONDS):
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._sessions: dict[str, tuple[str, float]] = {}

    def _prune(self, now: float) -> None:
        expired = [tok for tok, (_, exp) in self._sessions.items() if exp <= now]
        for tok in expired:
            self._sessions.pop(tok, None)

    def create(self, username: str) -> str:
        now = time.time()
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._prune(now)
            self._sessions[token] = (username, now + self.ttl_seconds)
        return token

    def verify(self, token: str | None) -> str | None:
        if not token:
            return None
        now = time.time()
        with self._lock:
            record = self._sessions.get(token)
            if not record:
                return None
            username, expires_at = record
            if expires_at <= now:
                self._sessions.pop(token, None)
                return None
            return username

    def revoke(self, token: str | None) -> None:
        if not token:
            return
        with self._lock:
            self._sessions.pop(token, None)

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()

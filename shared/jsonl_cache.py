"""Resumable keyed records in a single JSONL file with process-safe file locking."""
import fcntl
import json
from pathlib import Path
import threading


class JsonlCache:
    def __init__(self, path, legacy_dir=None):
        self.path = Path(path)
        self.legacy_dir = Path(legacy_dir) if legacy_dir is not None else None
        self._rows = {}
        self._offset = 0
        self._lock = threading.RLock()

    def _refresh(self, handle, repair=False):
        handle.seek(0, 2)
        if handle.tell() < self._offset:
            self._rows.clear()
            self._offset = 0
        handle.seek(self._offset)
        while True:
            start = handle.tell()
            line = handle.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                # A killed writer may leave only its final record incomplete.
                if repair:
                    handle.seek(start)
                    handle.truncate()
                break
            try:
                record = json.loads(line)
                key, value = record['key'], record['value']
                if not isinstance(key, str):
                    raise ValueError('cache key must be a string')
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f'Invalid cache record in {self.path} at byte {start}') from exc
            self._rows[key] = value
            self._offset = handle.tell()

    def records(self):
        with self._lock:
            if self.path.exists():
                with self.path.open('rb') as handle:
                    fcntl.flock(handle, fcntl.LOCK_SH)
                    self._refresh(handle)
            return dict(self._rows)

    def get(self, key, default=None):
        key = str(key)
        with self._lock:
            if self.path.exists():
                with self.path.open('rb') as handle:
                    fcntl.flock(handle, fcntl.LOCK_SH)
                    self._refresh(handle)
            if key in self._rows:
                return self._rows[key]
        if self.legacy_dir is not None:
            if Path(key).name != key or key in {'.', '..'}:
                raise ValueError('Unsafe legacy cache key')
            old = self.legacy_dir / f'{key}.json'
            if old.is_file():
                return json.loads(old.read_text())
        return default

    def put(self, key, value):
        key = str(key)
        data = (json.dumps({'key': key, 'value': value}, ensure_ascii=False) + '\n').encode()
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('a+b') as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                self._refresh(handle, repair=True)
                if key in self._rows and self._rows[key] == value:
                    return
                handle.seek(0, 2)
                handle.write(data)
                handle.flush()
                self._offset = handle.tell()
                self._rows[key] = value

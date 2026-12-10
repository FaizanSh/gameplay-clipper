"""Atomic run artifacts shared by the v0.2 stages."""

from contextlib import contextmanager
import json
import os
import tempfile
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


@contextmanager
def output_lock(directory):
    """Prevent overlapping writes to the same run. The OS releases the lock on exit."""
    path = directory / '.cache' / 'run.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as file:
        file.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt

                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f'Another process is using output folder {directory}') from error
        yield


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write('\n')
            file.close()
            temporary.replace(path)
        finally:
            if not file.closed:
                file.close()
            temporary.unlink(missing_ok=True)

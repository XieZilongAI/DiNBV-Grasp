import json
import os
import time
from pathlib import Path


def fsync_path(path):
    with Path(path).open("rb") as handle:
        os.fsync(handle.fileno())


def fsync_directory(path):
    if not hasattr(os, "O_DIRECTORY"):
        return
    descriptor = os.open(str(path), os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json_dump(value, path, indent=None):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        "%s.tmp.%d.%d" % (destination.name, os.getpid(), time.time_ns())
    )
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=indent)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        fsync_directory(destination.parent)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise

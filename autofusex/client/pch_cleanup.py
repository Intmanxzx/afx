"""Periodic cleanup of stale TorchAir wrapper PCH cache directories."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import signal
import time


def cache_root() -> Path:
    configured = os.environ.get("AUTOFUSEX_PCH_CACHE_DIR")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".cache" / "torchair_wrapper_pch_cache"


def cleanup(root: Path, max_age_days: float) -> dict:
    cutoff = time.time() - max(0.0, float(max_age_days)) * 86400
    removed = 0
    freed = 0
    if root.is_dir():
        for entry in root.iterdir():
            if not entry.is_dir() or entry.is_symlink():
                continue
            try:
                if entry.stat().st_mtime >= cutoff:
                    continue
                for path in entry.rglob("*"):
                    if path.is_file() and not path.is_symlink():
                        try:
                            freed += path.stat().st_size
                        except OSError:
                            pass
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
            except OSError:
                continue
    try:
        Path("/tmp/npu_pch_last_cleanup").write_text(str(int(time.time())))
    except OSError:
        pass
    return {"removed": removed, "freed_bytes": freed, "root": str(root)}


def run(*, interval: float = 3600.0, max_age_days: float = 7.0) -> int:
    root = cache_root()
    stopping = False

    def stop_handler(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    while not stopping:
        try:
            cleanup(root, max_age_days)
        except Exception:
            pass
        end = time.time() + max(60.0, float(interval))
        while not stopping and time.time() < end:
            time.sleep(min(5.0, max(0.1, end - time.time())))
    return 0


def main() -> int:
    interval = float(os.environ.get("AUTOFUSEX_PCH_CLEANUP_INTERVAL", "3600"))
    max_age = float(os.environ.get("AUTOFUSEX_PCH_MAX_AGE_DAYS", "7"))
    return run(interval=interval, max_age_days=max_age)


if __name__ == "__main__":
    raise SystemExit(main())

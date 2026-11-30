"""Compile/execute split coordinator for transferable backends.

This module deliberately contains no Torch logic. A backend supplies the
export/load hooks and the coordinator owns queue backpressure and cleanup.
"""
from pathlib import Path
import uuid

from .compiled_queue import CompiledArtifactQueue, QueueFull
from .stages import can_split_backend
from .cache_manifest import validate as validate_manifest


class SplitCoordinator:
    def __init__(self, queue_path, artifact_dir, *, max_items=32):
        self.queue = CompiledArtifactQueue(queue_path, max_items=max_items)
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def supported(self, adapter):
        return can_split_backend(getattr(adapter, 'capabilities', None))

    def publish(self, adapter, prepared, metadata):
        if not self.supported(adapter):
            raise RuntimeError('backend does not support transferable compilation')
        token = str(uuid.uuid4())
        target = self.artifact_dir / token
        target.mkdir(mode=0o700)
        try:
            artifact = adapter.export_compiled(prepared, target)
            payload = dict(metadata, artifact=artifact, directory=str(target), token=token)
            self.queue.put(payload)
            return payload
        except Exception:
            self._remove(target)
            raise

    def consume(self, adapter, owner):
        item = self.queue.claim(owner)
        if item is None:
            return None
        metadata = item['metadata']
        try:
            manifest = metadata.get('manifest')
            if manifest is not None and not validate_manifest(manifest, metadata['directory']):
                raise ValueError('compiled artifact manifest validation failed')
            prepared = adapter.load_compiled(metadata['artifact'], metadata['directory'])
            return item['id'], metadata, prepared
        except Exception:
            self.queue.requeue(item['id'], owner)
            self._remove(Path(metadata['directory']))
            raise

    def complete(self, identity, owner, metadata):
        self.queue.ack(identity, owner)
        self._remove(Path(metadata['directory']))

    def recover(self):
        """Remove artifact directories no longer represented in the queue."""
        live = {Path(row.get('directory', '')).resolve() for row in self.queue.metadata()}
        removed = 0
        for child in self.artifact_dir.iterdir() if self.artifact_dir.exists() else ():
            if child.is_dir() and child.resolve() not in live:
                self._remove(child); removed += 1
        return removed

    @staticmethod
    def _remove(path):
        import shutil
        shutil.rmtree(path, ignore_errors=True)


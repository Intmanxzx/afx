"""Content-addressed Baize import assets and incremental directory scanning."""
import hashlib
import json
import os
import tempfile
from pathlib import Path, PurePosixPath

from autofusex.client.artifacts import atomic
from .extract import extract, VERSION, SkippedFramework

MAX_SOURCE_BYTES = 512 * 1024


def put_bytes(path, raw):
    """Publish complete immutable content atomically, including concurrent imports."""
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.asset-')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
        if path.read_bytes() != raw:
            raise ValueError('asset checksum conflict')
    finally:
        Path(temporary).unlink(missing_ok=True)


def register(root, relative, raw):
    path = PurePosixPath(relative)
    if path.is_absolute() or '..' in path.parts or path.as_posix() != relative or '\\' in relative:
        raise ValueError('invalid source path')
    if path.suffix != '.py' or len(raw) > MAX_SOURCE_BYTES:
        raise ValueError('expected Python source of at most 512 KiB')
    digest = hashlib.sha256(raw).hexdigest()
    root = Path(root)
    target = root / 'sources' / digest
    target.mkdir(parents=True, exist_ok=True)
    source_path = target / 'original.py'
    put_bytes(source_path, raw)
    record = dict(source='baize', path=relative, source_sha256=digest, converter_version=VERSION)
    try:
        extracted = extract(raw.decode('utf-8-sig'))
        code = extracted['code']
        code_digest = hashlib.sha256(code.encode()).hexdigest()
        destination = root / 'extracted' / code_digest
        destination.mkdir(parents=True, exist_ok=True)
        put_bytes(destination / 'factory.py', code.encode())
        record.update(state='extracted', extraction_sha256=code_digest, environment=extracted['environment'])
        specification = dict(extraction_sha256=code_digest, environment=extracted['environment'], converter_version=VERSION)
        record['specification_sha256'] = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
    except SkippedFramework as exc:
        record.update(state='skipped', framework='tensorflow', reason=str(exc))
    except (SyntaxError, ValueError, UnicodeError) as exc:
        record.update(state='unsupported', reason=str(exc))
    return record


def scan(root, source):
    source = Path(source).expanduser()
    if source.is_symlink():
        raise ValueError('symlink sources are unsupported')
    source = source.resolve(strict=True)
    files = sorted(source.rglob('*.py')) if source.is_dir() else [source]
    records = []
    for path in files:
        relative = path.relative_to(source).as_posix() if source.is_dir() else path.name
        if path.is_symlink():
            records.append(dict(path=relative, state='unsupported', reason='symlink source'))
            continue
        if path.stat().st_size > MAX_SOURCE_BYTES:
            records.append(dict(path=relative, state='unsupported', reason='source exceeds 512 KiB'))
            continue
        records.append(register(root, relative, path.read_bytes()))
    identity = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    report = dict(source='baize', batch_id=identity, converter_version=VERSION, items=records,
                  extracted=sum(r['state'] == 'extracted' for r in records),
                  skipped=sum(r['state'] == 'skipped' for r in records),
                  unsupported=sum(r['state'] == 'unsupported' for r in records))
    batches = Path(root) / 'batches'
    batches.mkdir(parents=True, exist_ok=True)
    atomic(batches / (identity + '.json'), report)
    return report

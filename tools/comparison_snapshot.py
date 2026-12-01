"""Private rehearsal snapshot with pinned read transactions during live uploads."""
import argparse
import os
from pathlib import Path
import shutil
import sqlite3


def snapshot(source, destination):
    source, destination = Path(source), Path(destination)
    os.umask(0o077)
    destination.mkdir(mode=0o700)
    for name in ('core.db', 'content.db'):
        with sqlite3.connect(f'file:{source / name}?mode=ro', uri=True) as reader:
            reader.execute('BEGIN')
            reader.execute('SELECT COUNT(*) FROM sqlite_master').fetchone()
            with sqlite3.connect(destination / name) as writer:
                reader.backup(writer, pages=4096)
                assert writer.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
            reader.rollback()
        print(name + ' snapshot verified', flush=True)
    shutil.copy2(source / 'secret.key', destination / 'secret.key')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('destination')
    args = parser.parse_args()
    snapshot(args.source, args.destination)

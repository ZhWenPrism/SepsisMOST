"""Recover a set of output files if publication fails."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import tempfile


@contextmanager
def staged_outputs(targets):
    targets = tuple(Path(path) for path in targets)
    if not targets or len(set(targets)) != len(targets) or len({path.parent for path in targets}) != 1:
        raise ValueError("output destinations must be distinct files in one directory")
    for target in targets:
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError("output destinations must be regular files")
    stage = Path(tempfile.mkdtemp(prefix=".training-", dir=targets[0].parent))
    staged = tuple(stage / (str(index) + target.suffix) for index, target in enumerate(targets))
    backups, published, retain = {}, [], False
    try:
        yield staged
        if any(not path.is_file() for path in staged):
            raise ValueError("every staged output must be written before publication")
        for index, target in enumerate(targets):
            if target.exists():
                backup = stage / ("backup-" + str(index))
                shutil.copy2(target, backup)
                backups[index] = backup
        try:
            for index, (source, target) in enumerate(zip(staged, targets)):
                os.replace(source, target)
                published.append(index)
        except BaseException as error:
            failures = []
            for index in reversed(published):
                try:
                    if index in backups:
                        os.replace(backups[index], targets[index])
                    else:
                        targets[index].unlink()
                except BaseException as restore_error:
                    failures.append(restore_error)
            if failures:
                retain = True
                raise RuntimeError(f"output publication failed; recovery copies retained at {stage}") from error
            raise
    finally:
        if not retain:
            shutil.rmtree(stage)

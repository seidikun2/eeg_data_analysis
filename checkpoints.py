"""Atomic, content-addressed checkpoints for trusted local analysis storage."""

import hashlib
import importlib.metadata
import json
import pickle
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def stage_lock(path):
    with path.open("a+b") as lock:
        if sys.platform == "win32":
            import msvcrt

            if lock.tell() == 0:
                lock.write(b"\0")
            lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


class Checkpoints:
    def __init__(self, path, force=False):
        self.path = Path(path)
        self.force = force
        self.completed = set()
        self.versions = {
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "mne", "scipy", "scikit-learn",
                         "pyriemann", "matplotlib", "plotly", "pillow")
        }
        self.versions["python"] = sys.version

    def key(self, stage, inputs, modules, dependencies):
        sources = {name: file_digest(Path(__file__).with_name(name)) for name in modules}
        return digest([stage, inputs, sources, file_digest(__file__),
                       {name: self.versions[name] for name in (*dependencies, "python")}])

    def get(self, stage, key, work, destination=None):
        stage_path = self.path / stage
        stage_path.mkdir(parents=True, exist_ok=True)
        with stage_lock(stage_path / f".{key}.lock"):
            return self._get_locked(stage_path, stage, key, work, destination)

    def _get_locked(self, stage_path, stage, key, work, destination):
        target = stage_path / key
        if target.is_dir() and (not self.force or (stage, key) in self.completed):
            try:
                with (target / "result.pkl").open("rb") as stream:
                    value = pickle.load(stream)
                if destination is not None:
                    shutil.copytree(target / "artifacts", destination, dirs_exist_ok=True)
            except (OSError, EOFError, pickle.UnpicklingError):
                pass
            else:
                return value
        temporary = Path(tempfile.mkdtemp(prefix=".pending-", dir=stage_path))
        try:
            artifacts = temporary / "artifacts"
            artifacts.mkdir()
            value = work(artifacts)
            with (temporary / "result.pkl").open("wb") as stream:
                pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
            if target.is_dir():
                # Move the old checkpoint aside under the same lock. If the
                # process stops between renames the missing key is recomputed.
                target.rename(temporary / "old")
                shutil.rmtree(temporary / "old")
            temporary.rename(target)
            if destination is not None:
                shutil.copytree(target / "artifacts", destination, dirs_exist_ok=True)
            self.completed.add((stage, key))
            return value
        finally:
            shutil.rmtree(temporary, ignore_errors=True)

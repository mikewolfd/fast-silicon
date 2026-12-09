"""Non-blocking bidirectional legacy ``fcntl.flock`` GPU-lock interop.

Provides zero-dependency compatibility with existing scripts and tests that
serialize directly on ``/tmp/m4_gpu_validation.lock`` or
``/tmp/m5_gpu_validation.lock`` via raw ``fcntl.flock(LOCK_EX)``.

Key guarantees:
- Canonicalizes lock paths with ``os.path.realpath`` so macOS ``/tmp`` vs
  ``/private/tmp`` symlinks always resolve identically.
- Non-blocking acquisition (``LOCK_EX | LOCK_NB`` with brief bounded retry)
  raises ``LegacyLockBusyError`` immediately when an external script holds the
  lock, letting a pull worker release the lease cleanly without stalling.
- Exports all three lock-inheritance environment variables to child processes:
  ``FAST_SILICON_GPU_LOCK_HELD_PATH``, ``FAST_SILICON_GPU_LOCK_HELD="1"`` (fixing
  latent M5 self-deadlock), and ``M4_GPU_LOCK_HELD="1"`` strictly scoped to the
  canonical M4 default lock path.
- Opens the lock descriptor with ``O_CLOEXEC`` so child processes never inherit
  the open file description; ownership remains strictly with the parent guard.
"""

from __future__ import annotations

import errno
import fcntl
import os
from pathlib import Path
import threading
import time

DEFAULT_M4_LOCK_PATH = "/tmp/m4_gpu_validation.lock"
DEFAULT_M5_LOCK_PATH = "/tmp/m5_gpu_validation.lock"
GPU_LOCK_HELD_PATH_ENV = "FAST_SILICON_GPU_LOCK_HELD_PATH"
M4_LOCK_HELD_ENV = "M4_GPU_LOCK_HELD"
GENERIC_GPU_LOCK_HELD_ENV = "FAST_SILICON_GPU_LOCK_HELD"


class LegacyLockBusyError(RuntimeError):
    """Raised when a legacy ``fcntl.flock`` file is already held by another owner."""

    def __init__(self, message: str, *, lock_path: str) -> None:
        super().__init__(message)
        self.lock_path = lock_path


def canonical_lock_path(lock_path: str | Path) -> str:
    """Resolve symlinks and relative segments (handling macOS ``/tmp`` -> ``/private/tmp``)."""
    return os.path.realpath(os.path.abspath(os.fspath(lock_path)))


class LegacyFlockGuard:
    """Thread-safe, idempotent non-blocking guard around a legacy ``flock`` file."""

    def __init__(self, lock_path: str | Path) -> None:
        self._raw_path = os.fspath(lock_path)
        self._canonical_path = canonical_lock_path(lock_path)
        self._fd: int | None = None
        self._lock = threading.Lock()

    @property
    def lock_path(self) -> str:
        """Canonicalized lock file path (``os.path.realpath``)."""
        return self._canonical_path

    @property
    def raw_lock_path(self) -> str:
        return self._raw_path

    @property
    def held(self) -> bool:
        with self._lock:
            return self._fd is not None

    def acquire_nonblocking(
        self,
        retry_sec: float = 0.2,
        poll_sec: float = 0.02,
    ) -> LegacyFlockGuard:
        """Acquire ``LOCK_EX | LOCK_NB`` with brief bounded retry, or raise ``LegacyLockBusyError``."""
        with self._lock:
            if self._fd is not None:
                return self

            parent = Path(self._canonical_path).parent
            parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
            fd = os.open(self._canonical_path, flags, 0o666)
            deadline = time.monotonic() + max(0.0, float(retry_sec))
            sleep_step = max(0.001, float(poll_sec))

            try:
                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        self._fd = fd
                        return self
                    except OSError as exc:
                        if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                            raise
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            raise LegacyLockBusyError(
                                f"Legacy flock is currently held by another process: {self._canonical_path}",
                                lock_path=self._canonical_path,
                            ) from exc
                        time.sleep(min(sleep_step, remaining))
            except BaseException:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise

    def child_env_vars(self) -> dict[str, str]:
        """Return child environment variables preventing parent-child flock self-deadlock."""
        env: dict[str, str] = {
            GPU_LOCK_HELD_PATH_ENV: self._canonical_path,
            GENERIC_GPU_LOCK_HELD_ENV: "1",
        }
        if self._canonical_path == canonical_lock_path(DEFAULT_M4_LOCK_PATH):
            env[M4_LOCK_HELD_ENV] = "1"
        return env

    def release(self) -> None:
        """Idempotently unlock and close the lock file descriptor."""
        with self._lock:
            fd = self._fd
            if fd is None:
                return
            self._fd = None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> LegacyFlockGuard:
        return self.acquire_nonblocking()

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


def is_lock_busy(lock_path: str | Path) -> bool:
    """Non-blocking probe returning ``True`` iff another open fd holds ``LOCK_EX`` on ``lock_path``.

    Does not create the lock file if it does not already exist.
    """
    canonical = canonical_lock_path(lock_path)
    if not os.path.exists(canonical):
        return False

    cloexec = getattr(os, "O_CLOEXEC", 0)
    fd: int | None = None
    try:
        try:
            fd = os.open(canonical, os.O_RDONLY | cloexec)
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                return False
            fd = os.open(canonical, os.O_RDWR | cloexec)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                return True
            if exc.errno in (errno.EBADF, errno.EINVAL):
                old_fd = fd
                fd = None
                os.close(old_fd)
                fd = os.open(canonical, os.O_RDWR | cloexec)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc2:
                    if exc2.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                        return True
                    raise
            else:
                raise
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        return False
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            return False
        raise
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


__all__ = [
    "DEFAULT_M4_LOCK_PATH",
    "DEFAULT_M5_LOCK_PATH",
    "GENERIC_GPU_LOCK_HELD_ENV",
    "GPU_LOCK_HELD_PATH_ENV",
    "LegacyFlockGuard",
    "LegacyLockBusyError",
    "M4_LOCK_HELD_ENV",
    "canonical_lock_path",
    "is_lock_busy",
]

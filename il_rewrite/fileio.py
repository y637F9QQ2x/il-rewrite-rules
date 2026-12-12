"""Bounded, atomic text-file access for rules files.

This lives outside :mod:`.core`, which does no file I/O.  The plugin deletes
exactly one kind of file: the temporary file that :func:`write_text_file`
itself created, after a failed write.  That deletion goes through
:func:`_delete_own_temporary`, the single, allowlisted place where a file is
removed (``tests/test_engineering_rules.py`` enforces it).
"""

from __future__ import annotations

import os
import tempfile
from typing import AbstractSet, Any

from .core.errors import ConfigError, ParseError
from .core.limits import MAX_RULES_FILE_BYTES

__all__ = ["read_text_file", "write_text_file", "file_signature"]


def _check_path(path: Any) -> str:
    if not isinstance(path, str) or not path.strip() or "\x00" in path:
        raise ConfigError("expected a file path")
    return os.path.expanduser(path.strip())


def read_text_file(path: str, max_bytes: int = MAX_RULES_FILE_BYTES) -> str:
    """Read a UTF-8 text file of at most ``max_bytes`` bytes (a BOM is dropped).

    Raises :class:`~.core.errors.ConfigError` when the file cannot be read and
    :class:`~.core.errors.ParseError` when it is too large or not valid UTF-8.
    """
    path = _check_path(path)
    try:
        with open(path, "rb") as handle:
            data = handle.read(max_bytes + 1)
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror or exc}") from None
    if len(data) > max_bytes:
        raise ParseError(f"{path} is larger than {max_bytes} bytes")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ParseError(f"{path} is not valid UTF-8 (byte {exc.start})") from None


def _delete_own_temporary(path: str, created: AbstractSet[str]) -> bool:
    """Delete ``path`` only if it is in ``created``; the plugin's one and only file deletion.

    Allowlist: ``created`` holds exactly the temporary file names that
    :func:`write_text_file` received from ``tempfile.mkstemp`` during the
    current call.  Any other path (a user's file, the export target, anything
    the plugin did not just create) is refused and left untouched.  Returns
    whether the file was removed.
    """
    if path not in created:
        return False
    try:
        os.unlink(path)
    except OSError:
        return False
    return True


def write_text_file(path: str, text: str) -> None:
    """Write ``text`` as UTF-8, atomically (temporary file, then rename)."""
    path = _check_path(path)
    if not isinstance(text, str):
        raise ConfigError("expected text to write")
    data = text.encode("utf-8")
    directory = os.path.dirname(os.path.abspath(path)) or "."
    try:
        handle, temporary = tempfile.mkstemp(prefix=".il-rewrite-", suffix=".tmp", dir=directory)
    except OSError as exc:
        raise ConfigError(f"cannot write {path}: {exc.strerror or exc}") from None
    created = frozenset((temporary,))
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    except OSError as exc:
        # Only the temporary file created above is cleaned up; ``path`` itself is never deleted.
        _delete_own_temporary(temporary, created)
        raise ConfigError(f"cannot write {path}: {exc.strerror or exc}") from None


def file_signature(path: str) -> tuple:
    """``(path, size, mtime_ns)``, or ``(path, None, None)`` when the file is missing (a cache key)."""
    path = _check_path(path)
    try:
        status = os.stat(path)
    except OSError:
        return (path, None, None)
    return (path, status.st_size, status.st_mtime_ns)

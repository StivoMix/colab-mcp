"""Remembers executions on disk, so a killed server process doesn't lose track of them.

MCP clients kill and respawn the server freely (e.g. after a request timeout). Two things
let the next process carry on:

  executions/<id>.json   code, status and output so far of recent executions
  sessions/<n>.json      the Jupyter session id; reconnecting with the same one makes
                         Jupyter replay everything the kernel printed in between

Several servers can run at once (Claude Code + Claude Desktop). They must not share a
session id - Jupyter would keep disconnecting one in favour of the other - so each holds
an OS file lock on its session, which is released even if the process is killed.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import IO, Any

log = logging.getLogger(__name__)

KEEP = 50
MAX_SESSIONS = 16


def _try_lock(f: IO) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def write_json(path: Path, data: Any) -> None:
    """Atomic write; retries because Windows refuses to replace a file being read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 4:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.02)


def read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


class Journal:
    def __init__(self, home: Path):
        self.exec_dir = home / "executions"
        self.session_dir = home / "sessions"
        self._lock_file: IO | None = None
        self._session_path: Path | None = None
        self.session_id: str = uuid.uuid4().hex

    # --------------------------------------------------------------- session

    def claim_session(self, runtime: str, kernel_id: str) -> str:
        """Take over the session a dead server used on this kernel, or start a new one."""
        self.release()
        self.session_dir.mkdir(parents=True, exist_ok=True)
        free: list[tuple[Path, IO, dict[str, Any]]] = []
        for n in range(MAX_SESSIONS):
            path = self.session_dir / f"{n}.json"
            f = open(path.with_suffix(".lock"), "a+b")
            if _try_lock(f):
                free.append((path, f, read_json(path)))
            else:
                f.close()
        if not free:
            self.session_id = uuid.uuid4().hex
            return self.session_id

        want = {"runtime": runtime, "kernel_id": kernel_id}
        same = [x for x in free if {k: x[2].get(k) for k in want} == want]
        # with several to choose from, the latest one is the one just killed
        chosen = max(same, key=lambda x: x[2].get("claimed_at", 0)) if same else free[0]
        for path, f, _ in free:
            if f is not chosen[1]:
                f.close()
        self._session_path, self._lock_file, old = chosen
        self.session_id = old["session_id"] if same else uuid.uuid4().hex
        write_json(
            self._session_path,
            {**want, "session_id": self.session_id, "claimed_at": time.time()},
        )
        return self.session_id

    def release(self) -> None:
        if self._lock_file:
            self._lock_file.close()
            self._lock_file = None

    # ------------------------------------------------------------ executions

    def save(self, record: dict[str, Any]) -> None:
        try:
            write_json(
                self.exec_dir / f"{record['id']}.json",
                {**record, "session_id": self.session_id},
            )
            if record["finished_at"]:
                self._prune()
        except OSError as e:
            log.warning("couldn't save execution %s: %s", record["id"], e)

    def load(self, execution_id: str) -> dict[str, Any] | None:
        if not re.fullmatch(r"[0-9a-f]{8,64}", execution_id):
            return None
        return read_json(self.exec_dir / f"{execution_id}.json") or None

    def recent(self) -> list[dict[str, Any]]:
        """Newest first."""
        records = [read_json(p) for p in self.exec_dir.glob("*.json")]
        records = [r for r in records if r.get("id") and r.get("created_at")]
        return sorted(records, key=lambda r: r["created_at"], reverse=True)

    def unfinished(self) -> list[dict[str, Any]]:
        """What the previous owner of our session left behind, oldest first."""
        return [
            r
            for r in reversed(self.recent())
            if not r.get("finished_at") and r.get("session_id") == self.session_id
        ]

    def _prune(self) -> None:
        files = sorted(self.exec_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
        for p in files[:-KEEP]:
            if read_json(p).get("finished_at"):
                p.unlink(missing_ok=True)

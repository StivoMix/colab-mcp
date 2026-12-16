"""Talks to the Jupyter server running on a Colab VM.

Every request goes through Colab's runtime proxy, authenticated by the
`X-Colab-Runtime-Proxy-Token` header (the token comes from the runtime's
connectionInfo and is refreshed by RuntimeManager before it expires).
"""

from __future__ import annotations

import asyncio
import base64
import datetime as dt
import json
import logging
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx
import websockets
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed, InvalidStatus

from colab_mcp.errors import ColabMCPError, Stage

log = logging.getLogger(__name__)

PROXY_TOKEN_HEADER = "X-Colab-Runtime-Proxy-Token"
CLIENT_AGENT_HEADER = "X-Colab-Client-Agent"
CLIENT_AGENT = "colab-mcp"
SESSION_PATH = "colab-mcp/session.ipynb"
OPS_SESSION_PATH = "colab-mcp/ops.ipynb"


class JupyterServer:
    """REST access to the runtime's Jupyter server."""

    def __init__(
        self,
        base_url: str,
        token: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, read=120.0), transport=transport
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    def headers(self) -> dict[str, str]:
        return {PROXY_TOKEN_HEADER: self.token, CLIENT_AGENT_HEADER: CLIENT_AGENT}

    async def request(
        self,
        method: str,
        path: str,
        *,
        what: str,
        stage: Stage = Stage.KERNEL,
        allow_404: bool = False,
        **kw,
    ) -> httpx.Response:
        url = f"{self.base_url}/{path.lstrip('/')}"
        try:
            resp = await self._http.request(method, url, headers=self.headers(), **kw)
        except httpx.HTTPError as e:
            raise ColabMCPError(
                stage,
                f"{what} failed: couldn't reach the runtime.",
                fix="The runtime may have been shut down. Call `status`; if it's gone call `start_runtime`.",
                details=repr(e),
            ) from e
        log.info("%s %s -> %s", method, path, resp.status_code)
        if resp.status_code in (401, 403):
            raise ColabMCPError(
                stage,
                f"{what} failed: the runtime rejected our access token (HTTP {resp.status_code}).",
                fix="Call `start_runtime` to refresh the connection; if that fails the runtime was "
                "reclaimed and a new one will be created.",
                details=resp.text[:300],
            )
        if resp.status_code == 404 and stage != Stage.FILES and not allow_404:
            raise ColabMCPError(
                stage,
                f"{what} failed: not found on the runtime (HTTP 404).",
                fix="The kernel or runtime may have restarted. Call `start_runtime` to reconnect.",
                details=resp.text[:300],
            )
        return resp

    async def get_or_create_kernel(self, path: str = SESSION_PATH) -> str:
        resp = await self.request("GET", "api/sessions", what="Listing kernel sessions")
        if resp.is_success:
            for s in resp.json():
                if s.get("path") == path and s.get("kernel", {}).get("id"):
                    return s["kernel"]["id"]
        resp = await self.request(
            "POST",
            "api/sessions",
            what="Starting a Python kernel",
            json={
                "path": path,
                "name": path.rsplit("/", 1)[-1],
                "type": "notebook",
                "kernel": {"name": "python3"},
            },
        )
        if not resp.is_success:
            raise ColabMCPError(
                Stage.KERNEL,
                f"Starting a Python kernel failed (HTTP {resp.status_code}).",
                fix="Retry `start_runtime`. If it persists, `stop_runtime` and start a new one.",
                details=resp.text[:500],
            )
        return resp.json()["kernel"]["id"]

    async def kernel_info(self, kernel_id: str) -> dict[str, Any] | None:
        """{execution_state, last_activity, ...}, or None if the kernel doesn't exist."""
        resp = await self.request(
            "GET", f"api/kernels/{kernel_id}", what="Checking kernel", allow_404=True
        )
        return resp.json() if resp.is_success else None

    async def interrupt(self, kernel_id: str) -> None:
        resp = await self.request(
            "POST", f"api/kernels/{kernel_id}/interrupt", what="Interrupting kernel"
        )
        if not resp.is_success:
            raise ColabMCPError(
                Stage.KERNEL,
                f"Interrupt failed (HTTP {resp.status_code}).",
                details=resp.text[:300],
            )

    async def restart(self, kernel_id: str) -> None:
        resp = await self.request(
            "POST", f"api/kernels/{kernel_id}/restart", what="Restarting kernel"
        )
        if not resp.is_success:
            raise ColabMCPError(
                Stage.KERNEL,
                f"Restart failed (HTTP {resp.status_code}).",
                details=resp.text[:300],
            )

    async def resources(self) -> dict[str, Any] | None:
        try:
            resp = await self.request(
                "GET", "api/colab/resources", what="Reading resources"
            )
        except ColabMCPError:
            return None
        return resp.json() if resp.is_success else None

    # ---------------------------------------------------------------- files

    _root: str | None = None

    async def api_path(self, path: str) -> str:
        """Map a runtime path (absolute, or relative to /content) to a Jupyter contents-API path.

        Colab's Jupyter server may be rooted at "/" or at "/content"; probe once.
        """
        import posixpath

        p = path.replace("\\", "/")
        if not p.startswith("/"):
            p = "/content/" + p
        p = posixpath.normpath(p)
        if self._root is None:
            resp = await self.request(
                "GET",
                "api/contents/content",
                what="Probing file system",
                stage=Stage.FILES,
                params={"content": "0"},
            )
            self._root = "/" if resp.is_success else "/content"
        if self._root == "/":
            return p.lstrip("/")
        if p == "/content" or p.startswith("/content/"):
            return p[len("/content") :].lstrip("/")
        raise ColabMCPError(
            Stage.FILES,
            f"'{path}' is outside /content, which is the only folder the runtime's file API exposes.",
            fix="Use a path under /content, or copy the file there first with execute_code (e.g. !cp).",
        )

    def shown(self, api_rel: str) -> str:
        """Inverse of api_path, for messages."""
        prefix = "/" if self._root in (None, "/") else "/content/"
        return prefix + api_rel.lstrip("/")

    async def list_dir(self, path: str) -> list[dict[str, Any]]:
        resp = await self.request(
            "GET",
            f"api/contents/{path.strip('/')}",
            what=f"Listing {self.shown(path)}",
            stage=Stage.FILES,
            params={"content": "1"},
        )
        if resp.status_code == 404:
            raise ColabMCPError(
                Stage.FILES,
                f"'{self.shown(path)}' does not exist on the runtime.",
                fix="Paths are relative to /content (Colab's working dir) unless absolute.",
            )
        if not resp.is_success:
            raise ColabMCPError(
                Stage.FILES,
                f"Listing '{self.shown(path)}' failed (HTTP {resp.status_code}).",
                details=resp.text[:300],
            )
        model = resp.json()
        if model.get("type") != "directory":
            return [model]
        return model.get("content") or []

    async def download(self, path: str) -> bytes:
        resp = await self.request(
            "GET",
            f"api/contents/{path.strip('/')}",
            what=f"Downloading {self.shown(path)}",
            stage=Stage.FILES,
            params={"content": "1", "format": "base64", "type": "file"},
        )
        if resp.status_code == 404:
            raise ColabMCPError(
                Stage.FILES,
                f"'{self.shown(path)}' does not exist on the runtime.",
                fix="Use `list_runtime_files` to see what's there. Paths are relative to /content.",
            )
        if not resp.is_success:
            raise ColabMCPError(
                Stage.FILES,
                f"Downloading '{self.shown(path)}' failed (HTTP {resp.status_code}).",
                fix="Large files (>~100MB) may not download through the proxy; "
                "split them, or copy them to Google Drive from a cell.",
                details=resp.text[:300],
            )
        model = resp.json()
        content = model.get("content") or ""
        if model.get("format") == "base64":
            return base64.b64decode(content)
        return content.encode("utf-8")

    async def upload(self, path: str, data: bytes) -> None:
        path = path.strip("/")
        # make sure parent dirs exist
        parts = path.split("/")[:-1]
        for i in range(1, len(parts) + 1):
            d = "/".join(parts[:i])
            await self.request(
                "PUT",
                f"api/contents/{d}",
                what=f"Creating folder {d}",
                stage=Stage.FILES,
                json={"type": "directory"},
            )
        body = {
            "type": "file",
            "format": "base64",
            "content": base64.b64encode(data).decode("ascii"),
        }
        resp = await self.request(
            "PUT",
            f"api/contents/{path}",
            what=f"Uploading {self.shown(path)}",
            stage=Stage.FILES,
            json=body,
        )
        if not resp.is_success:
            raise ColabMCPError(
                Stage.FILES,
                f"Uploading '{self.shown(path)}' failed (HTTP {resp.status_code}).",
                fix="Very large uploads can exceed the proxy limit; try a smaller file "
                "or download it from a cell with !wget / gdown.",
                details=resp.text[:300],
            )

    async def delete_file(self, path: str) -> None:
        resp = await self.request(
            "DELETE",
            f"api/contents/{path.strip('/')}",
            what=f"Deleting {self.shown(path)}",
            stage=Stage.FILES,
        )
        if resp.status_code == 404:
            raise ColabMCPError(
                Stage.FILES, f"'{self.shown(path)}' does not exist on the runtime."
            )
        if not resp.is_success:
            raise ColabMCPError(
                Stage.FILES,
                f"Deleting '{self.shown(path)}' failed (HTTP {resp.status_code}).",
                details=resp.text[:300],
            )


# --------------------------------------------------------------------- execution

# UI-only requests Colab sends around every `!cmd`; nothing to do without a browser.
HARMLESS_UI_REQUESTS = {
    "cell_display_stdin",
    "cell_update_stdin",
    "cell_remove_stdin",
}


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


@dataclass
class Execution:
    """One piece of code sent (or waiting to be sent) to the kernel."""

    code: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    outputs: list[dict[str, Any]] = field(default_factory=list)
    execution_count: int | None = None
    # queued, running, then: ok | error | aborted | cancelled | lost | unknown
    status: str = "queued"
    notes: list[str] = field(default_factory=list)
    created_at: dt.datetime = field(default_factory=_now)
    started_at: dt.datetime | None = None
    finished_at: dt.datetime | None = None
    cell: tuple[str, str] | None = None  # (notebook path, cell id) to write back to
    group: str | None = None  # a failure cancels what is still queued in the group
    store_history: bool = True
    done: asyncio.Event = field(default_factory=asyncio.Event)

    acked: bool = False  # the kernel confirmed it began running this
    _reply_seen: bool = False
    _idle_seen: bool = False
    _clear_pending: bool = False

    @property
    def elapsed(self) -> float:
        if self.started_at is None:
            return 0.0
        return ((self.finished_at or _now()) - self.started_at).total_seconds()

    @property
    def preview(self) -> str:
        line = next((x.strip() for x in self.code.splitlines() if x.strip()), "")
        return line[:60] + ("..." if len(line) > 60 else "")

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def _add_output(self, out: dict[str, Any]) -> None:
        if self._clear_pending:
            self.outputs.clear()
            self._clear_pending = False
        if out["output_type"] == "stream" and self.outputs:
            last = self.outputs[-1]
            if last["output_type"] == "stream" and last["name"] == out["name"]:
                last["text"] += out["text"]
                return
        self.outputs.append(out)

    def to_record(self) -> dict[str, Any]:
        def iso(t: dt.datetime | None) -> str | None:
            return t.isoformat() if t else None

        return {
            "id": self.id,
            "code": self.code,
            "outputs": self.outputs,
            "execution_count": self.execution_count,
            "status": self.status,
            "notes": self.notes,
            "created_at": iso(self.created_at),
            "started_at": iso(self.started_at),
            "finished_at": iso(self.finished_at),
            "cell": list(self.cell) if self.cell else None,
        }

    @classmethod
    def from_record(cls, r: dict[str, Any]) -> "Execution":
        def parse(s: str | None) -> dt.datetime | None:
            return dt.datetime.fromisoformat(s) if s else None

        ex = cls(
            id=r["id"],
            code=r["code"],
            outputs=r.get("outputs") or [],
            execution_count=r.get("execution_count"),
            status=r["status"],
            notes=r.get("notes") or [],
            created_at=parse(r.get("created_at")) or _now(),
            started_at=parse(r.get("started_at")),
            finished_at=parse(r.get("finished_at")),
            cell=tuple(r["cell"]) if r.get("cell") else None,
        )
        if ex.finished_at:
            ex.done.set()
        return ex


def _msg(
    msg_type: str,
    content: dict[str, Any],
    session: str,
    channel: str = "shell",
    msg_id: str | None = None,
    parent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "header": {
            "msg_id": msg_id or uuid.uuid4().hex,
            "username": "colab-mcp",
            "session": session,
            "msg_type": msg_type,
            "version": "5.3",
            "date": _now().isoformat(),
        },
        "parent_header": parent or {},
        "metadata": {},
        "content": content,
        "channel": channel,
        "buffers": [],
    }


class KernelConnection:
    """Runs code on one kernel, one execution at a time, over one websocket.

    * The queue lives here rather than in the kernel, so a queued execution can be
      cancelled without touching the one that is running.
    * A dropped websocket does not fail the running code. Jupyter buffers a kernel's
      messages while nobody is connected and replays them to whoever reconnects with the
      same session id - which also works across a restart of this server.
    """

    def __init__(
        self, server: JupyterServer, kernel_id: str, session_id: str | None = None
    ):
        self.server = server
        self.kernel_id = kernel_id
        self.session_id = session_id or uuid.uuid4().hex
        self._ws: ClientConnection | None = None
        self._reader: asyncio.Task | None = None
        self._tasks: set[asyncio.Task] = set()
        self._send_lock = asyncio.Lock()
        self.current: Execution | None = None
        self.queue: deque[Execution] = deque()
        self.kernel_state: str = "unknown"
        self.last_disconnect_reason: str | None = None
        self.prelude: str | None = None  # silent code sent before the next execution
        self.on_change: Callable[[Execution], Any] | None = None
        self.on_disconnect: Callable[[], Any] | None = None

    @property
    def connected(self) -> bool:
        return (
            self._ws is not None
            and self._reader is not None
            and not self._reader.done()
        )

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def connect(self) -> None:
        if self.connected:
            return
        base = self.server.base_url
        ws_base = (
            "wss://" + base[len("https://") :]
            if base.startswith("https://")
            else "ws://" + base.split("://", 1)[-1]
        )
        url = f"{ws_base}/api/kernels/{self.kernel_id}/channels?session_id={self.session_id}"
        try:
            self._ws = await websockets.connect(
                url,
                additional_headers=self.server.headers(),
                max_size=None,
                open_timeout=30,
                ping_interval=20,
                ping_timeout=60,
            )
        except InvalidStatus as e:
            code = e.response.status_code
            raise ColabMCPError(
                Stage.KERNEL,
                f"The runtime refused the kernel connection (HTTP {code}).",
                fix="Call `start_runtime` to refresh the connection.",
                details=str(e),
            ) from e
        except (OSError, TimeoutError, websockets.WebSocketException) as e:
            raise ColabMCPError(
                Stage.KERNEL,
                "Couldn't open a websocket to the kernel.",
                fix="Check your network (corporate proxies/firewalls often block websockets), then retry.",
                details=repr(e),
            ) from e
        self._reader = asyncio.create_task(
            self._read_loop(self._ws), name="colab-kernel-reader"
        )
        log.info("kernel websocket connected to %s", self.kernel_id)
        if self.current is not None:
            self._spawn(self._settle_after_reconnect(self.current))
        self._spawn(self._pump())

    async def close(self, pending: tuple[str, str] | None = None) -> None:
        """Disconnect. `pending` = (status, note) ends unfinished executions; without it
        they are left as they are, to be picked up again by the next connection."""
        for t in list(self._tasks):
            t.cancel()
        if self._reader:
            self._reader.cancel()
        ws, self._ws = self._ws, None
        if pending:
            self.fail_all(*pending)
        if ws:
            await ws.close()

    def fail_all(self, status: str, note: str) -> None:
        running = [self.current] if self.current else []
        waiting = list(self.queue)
        self.current = None
        self.queue.clear()
        for ex in running:
            ex.note(note)
            self._finish(ex, status)
        for ex in waiting:
            ex.note(f"Never started: {note}")
            self._finish(ex, "cancelled")

    # ------------------------------------------------------------------ queue

    def submit(self, ex: Execution) -> Execution:
        self.queue.append(ex)
        self._changed(ex)
        self._spawn(self._pump())
        return ex

    def cancel_queued(self, ex: Execution, note: str) -> bool:
        if ex not in self.queue:
            return False
        self.queue.remove(ex)
        ex.note(note)
        self._finish(ex, "cancelled")
        return True

    async def _pump(self) -> None:
        async with self._send_lock:
            if self.current is not None or not self.queue or not self.connected:
                return
            ws = self._ws
            assert ws is not None
            ex = self.queue.popleft()
            self.current = ex
            ex.status = "running"
            ex.started_at = _now()
            self._changed(ex)  # recorded before it's sent, in case we get killed
            try:
                if self.prelude:
                    await ws.send(json.dumps(self._execute_msg(self.prelude)))
                    self.prelude = None
                await ws.send(json.dumps(self._execute_msg(ex.code, ex)))
            except ConnectionClosed:
                # not delivered: put it back, the reconnect will pump again
                self.current = None
                ex.status, ex.started_at = "queued", None
                self.queue.appendleft(ex)
                self._changed(ex)

    def _execute_msg(self, code: str, ex: Execution | None = None) -> dict[str, Any]:
        return _msg(
            "execute_request",
            {
                "code": code,
                "silent": ex is None,
                "store_history": ex is not None and ex.store_history,
                "user_expressions": {},
                "allow_stdin": False,
                "stop_on_error": ex is not None,
            },
            self.session_id,
            msg_id=ex.id if ex else None,
        )

    def _changed(self, ex: Execution) -> None:
        if self.on_change:
            try:
                self.on_change(ex)
            except Exception:  # bookkeeping must never kill the reader loop
                log.exception("execution callback failed")

    def _finish(self, ex: Execution, status: str | None = None) -> None:
        if ex.done.is_set():
            return
        ex.status = status or ("ok" if ex.status == "running" else ex.status)
        ex.finished_at = _now()
        if self.current is ex:
            self.current = None
        # on_change runs before waiters wake, so they see outputs already saved
        self._changed(ex)
        ex.done.set()
        if ex.group and ex.status != "ok":
            for other in [q for q in self.queue if q.group == ex.group]:
                self.cancel_queued(other, "Not run because an earlier cell failed.")
        if self.connected:
            self._spawn(self._pump())

    async def _settle_after_reconnect(self, ex: Execution) -> None:
        """If `ex` ended while we were away and its result wasn't replayed, say so
        rather than reporting it as running forever."""
        idle = 0
        while not ex.done.is_set() and self.connected:
            await asyncio.sleep(2)
            try:
                info = await self.server.kernel_info(self.kernel_id)
            except ColabMCPError:
                return
            state = (info or {}).get("execution_state")
            if state == "busy":
                return  # still going; normal messages take over
            idle += state == "idle"
            if idle >= 2 and not ex.done.is_set():
                if not ex._reply_seen:
                    ex.note(
                        "The kernel is idle, so this ended while disconnected, but its final result "
                        "never arrived. Check its side effects (files, variables) before re-running."
                    )
                self._finish(ex, None if ex._reply_seen else "unknown")

    # --------------------------------------------------------------- messages

    async def _read_loop(self, ws: ClientConnection) -> None:
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue  # binary protocol messages (widgets etc.) are ignored
                try:
                    self._dispatch(json.loads(raw))
                except Exception:
                    log.exception("failed to handle kernel message")
            self.last_disconnect_reason = "websocket closed by the runtime"
        except ConnectionClosed as e:
            self.last_disconnect_reason = f"websocket closed ({e})"
        except Exception as e:
            self.last_disconnect_reason = repr(e)
        log.warning("kernel connection lost: %s", self.last_disconnect_reason)
        self._ws = None
        self.kernel_state = "unknown"
        if self.on_disconnect:
            self.on_disconnect()

    def _answer_colab_request(self, msg: dict[str, Any], ex: Execution | None) -> None:
        """Answer what the Colab web page normally would, so code never hangs on it."""
        meta = msg.get("metadata") or {}
        kind, request_id = meta.get("colab_request_type"), meta.get("colab_msg_id")
        if request_id is None:
            return  # fire-and-forget UI hint
        value: dict[str, Any] = {"type": "colab_reply", "colab_msg_id": request_id}
        if kind not in HARMLESS_UI_REQUESTS:
            value["error"] = (
                f"'{kind}' needs the Colab web page, which isn't there when running through colab-mcp"
            )
            if ex:
                ex.note(
                    f"The code asked the Colab web page for '{kind}' (e.g. drive.mount(), "
                    "google.colab.auth, userdata.get(), files.upload()), which isn't available here. "
                    "Use `upload_file`/`download_file` for files and `set_env` for tokens."
                )
        reply = _msg(
            "input_reply",
            {"value": value, "status": "ok"},
            self.session_id,
            channel="stdin",
            parent=msg.get("header"),
        )
        self._spawn(self._send_quietly(reply))

    async def _send_quietly(self, msg: dict[str, Any]) -> None:
        if self._ws:
            try:
                await self._ws.send(json.dumps(msg))
            except ConnectionClosed:
                pass

    def _dispatch(self, msg: dict[str, Any]) -> None:
        msg_type = msg.get("msg_type") or msg.get("header", {}).get("msg_type")
        content = msg.get("content") or {}
        parent_id = (msg.get("parent_header") or {}).get("msg_id")
        ex = self.current if self.current and self.current.id == parent_id else None

        if msg_type == "status":
            self.kernel_state = content.get("execution_state", self.kernel_state)
            if self.kernel_state in ("dead", "restarting", "autorestarting"):
                self.fail_all(
                    "lost",
                    "The Python kernel crashed (most often out of memory), so all variables are gone.",
                )
                return
        if msg_type == "colab_request":
            self._answer_colab_request(msg, ex)
            return
        if ex is None:
            return

        if msg_type == "stream":
            ex._add_output(
                {
                    "output_type": "stream",
                    "name": content.get("name", "stdout"),
                    "text": content.get("text", ""),
                }
            )
        elif msg_type == "display_data":
            ex._add_output(
                {
                    "output_type": "display_data",
                    "data": content.get("data", {}),
                    "metadata": content.get("metadata", {}),
                }
            )
        elif msg_type == "execute_result":
            ex.execution_count = content.get("execution_count", ex.execution_count)
            ex._add_output(
                {
                    "output_type": "execute_result",
                    "data": content.get("data", {}),
                    "metadata": content.get("metadata", {}),
                    "execution_count": ex.execution_count,
                }
            )
        elif msg_type == "error":
            ex._add_output(
                {
                    "output_type": "error",
                    "ename": content.get("ename", ""),
                    "evalue": content.get("evalue", ""),
                    "traceback": content.get("traceback", []),
                }
            )
            ex.status = "error"
        elif msg_type == "clear_output":
            if content.get("wait"):
                ex._clear_pending = True
            else:
                ex.outputs.clear()
        elif msg_type == "execute_input":
            ex.acked = True
            ex.execution_count = content.get("execution_count", ex.execution_count)
        elif msg_type == "execute_reply":
            ex.execution_count = content.get("execution_count", ex.execution_count)
            if content.get("status") in ("error", "aborted"):
                ex.status = content["status"]
            ex._reply_seen = True
        elif msg_type == "status":
            ex.acked = True
            ex._idle_seen = content.get("execution_state") == "idle"

        if ex._reply_seen and ex._idle_seen:
            self._finish(ex)
        else:
            self._changed(ex)

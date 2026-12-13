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
        self, method: str, path: str, *, what: str, stage: Stage = Stage.KERNEL, **kw
    ) -> httpx.Response:
        url = f"{self.base_url}/{path.lstrip('/')}"
        try:
            resp = await self._http.request(method, url, headers=self.headers(), **kw)
        except httpx.HTTPError as e:
            raise ColabMCPError(
                stage,
                f"{what} failed: couldn't reach the runtime.",
                fix="The runtime may have been shut down. Call `runtime_status`; if it's gone call `start_runtime`.",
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
        if resp.status_code == 404 and stage != Stage.FILES:
            raise ColabMCPError(
                stage,
                f"{what} failed: not found on the runtime (HTTP 404).",
                fix="The kernel or runtime may have restarted. Call `start_runtime` to reconnect.",
                details=resp.text[:300],
            )
        return resp

    async def get_or_create_kernel(self) -> str:
        resp = await self.request("GET", "api/sessions", what="Listing kernel sessions")
        if resp.is_success:
            for s in resp.json():
                if s.get("path") == SESSION_PATH and s.get("kernel", {}).get("id"):
                    return s["kernel"]["id"]
        body = {
            "path": SESSION_PATH,
            "name": "session.ipynb",
            "type": "notebook",
            "kernel": {"name": "python3"},
        }
        resp = await self.request(
            "POST", "api/sessions", what="Starting a Python kernel", json=body
        )
        if not resp.is_success:
            raise ColabMCPError(
                Stage.KERNEL,
                f"Starting a Python kernel failed (HTTP {resp.status_code}).",
                fix="Retry `start_runtime`. If it persists, `stop_runtime` and start a new one.",
                details=resp.text[:500],
            )
        return resp.json()["kernel"]["id"]

    async def kernel_alive(self, kernel_id: str) -> bool:
        try:
            resp = await self.request(
                "GET", f"api/kernels/{kernel_id}", what="Checking kernel"
            )
        except ColabMCPError:
            return False
        return resp.is_success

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


@dataclass
class Execution:
    id: str
    code: str
    outputs: list[dict[str, Any]] = field(default_factory=list)
    execution_count: int | None = None
    status: str = "running"  # running | ok | error | aborted | lost
    notes: list[str] = field(default_factory=list)
    started_at: dt.datetime = field(
        default_factory=lambda: dt.datetime.now(dt.timezone.utc)
    )
    finished_at: dt.datetime | None = None
    done: asyncio.Event = field(default_factory=asyncio.Event)
    # set by whoever launched it, e.g. to write outputs back to a notebook cell
    on_done: list[Callable[["Execution"], Any]] = field(default_factory=list)

    _reply_seen: bool = False
    _idle_seen: bool = False
    _clear_pending: bool = False

    @property
    def elapsed(self) -> float:
        end = self.finished_at or dt.datetime.now(dt.timezone.utc)
        return (end - self.started_at).total_seconds()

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

    def _finish(self, status: str | None = None) -> None:
        if self.done.is_set():
            return
        if status:
            self.status = status
        elif self.status == "running":
            self.status = "ok"
        self.finished_at = dt.datetime.now(dt.timezone.utc)
        self.done.set()
        for cb in self.on_done:
            try:
                cb(self)
            except Exception:  # never let a callback kill the reader loop
                log.exception("execution on_done callback failed")


def _msg(
    msg_type: str, content: dict[str, Any], session: str, channel: str = "shell"
) -> dict[str, Any]:
    return {
        "header": {
            "msg_id": uuid.uuid4().hex,
            "username": "colab-mcp",
            "session": session,
            "msg_type": msg_type,
            "version": "5.3",
            "date": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "parent_header": {},
        "metadata": {},
        "content": content,
        "channel": channel,
        "buffers": [],
    }


class KernelConnection:
    """One websocket to /api/kernels/<id>/channels, multiplexing executions by msg_id."""

    def __init__(self, server: JupyterServer, kernel_id: str):
        self.server = server
        self.kernel_id = kernel_id
        self.session_id = uuid.uuid4().hex
        self._ws: ClientConnection | None = None
        self._reader: asyncio.Task | None = None
        self._pending: dict[str, Execution] = {}
        self.kernel_state: str = "unknown"
        self.last_disconnect_reason: str | None = None
        self.on_colab_request: Callable[[Execution, dict[str, Any]], Any] | None = None

    @property
    def connected(self) -> bool:
        return (
            self._ws is not None
            and self._reader is not None
            and not self._reader.done()
        )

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
                fix="Call `start_runtime` to refresh the connection. If the runtime was reclaimed "
                "a new one will be created.",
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
            self._read_loop(), name="colab-kernel-reader"
        )
        log.info("kernel websocket connected to %s", self.kernel_id)

    async def close(self) -> None:
        if self._reader:
            self._reader.cancel()
        if self._ws:
            await self._ws.close()
        self._ws = None
        self._fail_pending("lost", "The kernel connection was closed.")

    def _fail_pending(self, status: str, note: str) -> None:
        for ex in list(self._pending.values()):
            ex.notes.append(note)
            ex._finish(status)
        self._pending.clear()

    async def _read_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    continue  # binary protocol messages (widgets etc.) are ignored
                try:
                    self._dispatch(json.loads(raw))
                except Exception:
                    log.exception("failed to handle kernel message")
        except ConnectionClosed as e:
            self.last_disconnect_reason = (
                f"websocket closed (code {e.code}{', ' + e.reason if e.reason else ''})"
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.last_disconnect_reason = repr(e)
        else:
            self.last_disconnect_reason = "websocket closed by the runtime"
        log.warning("kernel connection lost: %s", self.last_disconnect_reason)
        self._ws = None
        self._fail_pending(
            "lost",
            f"Lost connection to the kernel ({self.last_disconnect_reason}). The code may or may not have "
            "finished on the runtime. Call `runtime_status` to check, then re-run if needed.",
        )

    def _dispatch(self, msg: dict[str, Any]) -> None:
        msg_type = msg.get("msg_type") or msg.get("header", {}).get("msg_type")
        content = msg.get("content") or {}
        parent_id = (msg.get("parent_header") or {}).get("msg_id")

        if msg_type == "status":
            self.kernel_state = content.get("execution_state", self.kernel_state)
            if self.kernel_state in ("dead",):
                self._fail_pending(
                    "lost",
                    "The kernel died (often out of memory). Call `restart_kernel`.",
                )
                return

        ex = self._pending.get(parent_id) if parent_id else None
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
        elif msg_type in ("display_data", "update_display_data"):
            if msg_type == "display_data":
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
            ex.execution_count = content.get("execution_count", ex.execution_count)
        elif msg_type == "execute_reply":
            ex.execution_count = content.get("execution_count", ex.execution_count)
            st = content.get("status")
            if st == "error":
                ex.status = "error"
            elif st == "aborted":
                ex.status = "aborted"
                ex.notes.append(
                    "Execution was aborted (a previous cell failed or the kernel was interrupted)."
                )
            ex._reply_seen = True
        elif msg_type == "input_request":
            ex.notes.append(
                "The code called input()/getpass(), which can't be answered through MCP. "
                "Pass values directly in code instead."
            )
        elif msg_type == "colab_request" or (msg.get("metadata") or {}).get(
            "colab_request_type"
        ):
            if self.on_colab_request:
                self.on_colab_request(ex, msg)

        if msg_type == "status" and content.get("execution_state") == "idle":
            ex._idle_seen = True
        if ex._reply_seen and ex._idle_seen:
            self._pending.pop(ex.id, None)
            ex._finish()

    async def execute(self, code: str) -> Execution:
        if not self.connected:
            await self.connect()
        assert self._ws is not None
        msg = _msg(
            "execute_request",
            {
                "code": code,
                "silent": False,
                "store_history": True,
                "user_expressions": {},
                "allow_stdin": False,
                "stop_on_error": True,
            },
            self.session_id,
        )
        ex = Execution(id=msg["header"]["msg_id"], code=code)
        self._pending[ex.id] = ex
        try:
            await self._ws.send(json.dumps(msg))
        except ConnectionClosed as e:
            self._pending.pop(ex.id, None)
            raise ColabMCPError(
                Stage.KERNEL,
                "The kernel connection dropped while sending code.",
                fix="Just retry - the connection is re-opened automatically.",
                details=repr(e),
            ) from e
        return ex

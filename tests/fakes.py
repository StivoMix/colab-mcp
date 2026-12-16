"""Test doubles: a fake Colab API (httpx MockTransport) and a fake Jupyter server.

The fake Jupyter server is a real websockets server on localhost: REST calls are
answered from `process_request`, and /api/kernels/<id>/channels speaks the Jupyter
messaging protocol, exec()-ing code in-process with stdout captured.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import contextlib
import datetime as dt
import io
import json
import re
import traceback
import uuid
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

PNG_1PX = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
        "1f15c4890000000d49444154789c6300010000000500010d0a2db40000000049454e44ae426082"
    )
).decode()


class FakeKernel:
    """Runs requests one at a time and, like Jupyter, buffers a session's messages while
    its websocket is gone and replays them when the same session id reconnects."""

    def __init__(self, server: "FakeJupyter", path: str):
        self.server = server
        self.path = path
        self.id = uuid.uuid4().hex
        self.ns: dict[str, Any] = {}
        self.count = 0
        self.state = "idle"
        self.sockets: dict[str, ServerConnection] = {}
        self.buffers: dict[str, list[str]] = {}
        self.requests: asyncio.Queue = asyncio.Queue()
        self.stdin: asyncio.Queue = asyncio.Queue()
        self.running: asyncio.Task | None = None
        self.worker = asyncio.create_task(self.work())

    def model(self) -> dict[str, Any]:
        now = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
        return {"id": self.id, "execution_state": self.state, "last_activity": now}

    async def send(self, parent, msg_type, content, channel="iopub", metadata=None):
        session = parent["header"]["session"]
        data = json.dumps(
            {
                "header": {"msg_id": uuid.uuid4().hex, "msg_type": msg_type},
                "parent_header": parent["header"],
                "metadata": metadata or {},
                "content": content,
                "channel": channel,
                "msg_type": msg_type,
            }
        )
        try:
            await self.sockets[session].send(data)
        except (KeyError, ConnectionClosed):
            if self.server.buffering:
                self.buffers.setdefault(session, []).append(data)

    async def work(self):
        while True:
            msg = await self.requests.get()
            self.state = "busy"
            self.running = asyncio.create_task(self.execute(msg))
            await asyncio.wait({self.running})
            self.running = None
            if self.requests.empty():
                self.state = "idle"

    async def execute(self, msg):
        code = msg["content"]["code"]
        await self.send(msg, "status", {"execution_state": "busy"})
        status = "ok"
        if msg["content"]["silent"]:
            self.server.silent.append(code)
        else:
            self.count += 1
            await self.send(
                msg, "execute_input", {"code": code, "execution_count": self.count}
            )
            self.server.executed.append(code)
            try:
                await self.run(msg, code)
            except asyncio.CancelledError:
                status = "error"
                await self.error(msg, "KeyboardInterrupt", "", ["KeyboardInterrupt"])
            except Exception as e:
                status = "error"
                tb = [f"\x1b[0;31m{x}\x1b[0m" for x in traceback.format_exception(e)]
                await self.error(msg, type(e).__name__, str(e), tb)
        await self.send(
            msg,
            "execute_reply",
            {"status": status, "execution_count": self.count},
            channel="shell",
        )
        await self.send(msg, "status", {"execution_state": "idle"})

    async def error(self, msg, ename, evalue, tb):
        await self.send(
            msg, "error", {"ename": ename, "evalue": evalue, "traceback": tb}
        )

    async def text(self, msg, text, name="stdout"):
        await self.send(msg, "stream", {"name": name, "text": text})

    async def colab_request(self, msg, kind, blocking):
        meta = {"colab_request_type": kind}
        if blocking:
            meta["colab_msg_id"] = 7
        await self.send(msg, "colab_request", {"request": {}}, metadata=meta)
        if blocking:
            reply = await self.stdin.get()
            assert reply["type"] == "colab_reply" and reply["colab_msg_id"] == 7
            if "error" in reply:
                raise RuntimeError(f"MessageError: {reply['error']}")

    async def run(self, msg, code):
        word, _, arg = code.partition(" ")
        if "@@colab-mcp@@" in code:
            await self.text(msg, self.server.helper(code) + "\n")
        elif word == "SLEEP":
            await asyncio.sleep(float(arg))
            await self.text(msg, "woke up\n")
        elif word == "TICK":  # one line every 0.1s
            for i in range(int(arg)):
                await self.text(msg, f"tick {i}\n")
                await asyncio.sleep(0.1)
        elif code == "PLOT":
            await self.send(
                msg,
                "display_data",
                {"data": {"image/png": PNG_1PX, "text/plain": "<Figure>"}},
            )
        elif code == "!ls":
            await self.colab_request(msg, "cell_display_stdin", blocking=False)
            await self.text(msg, "sample_data\n")
            await self.colab_request(msg, "cell_remove_stdin", blocking=False)
        elif code == "DRIVE":
            await self.colab_request(msg, "request_auth", blocking=True)
        elif code == "CRASH":
            await self.send(msg, "status", {"execution_state": "restarting"})
        else:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                try:
                    result = eval(compile(code, "<cell>", "eval"), self.ns)
                except SyntaxError:
                    exec(compile(code, "<cell>", "exec"), self.ns)
                    result = None
            if buf.getvalue():
                await self.text(msg, buf.getvalue())
            if result is not None:
                await self.send(
                    msg,
                    "execute_result",
                    {
                        "data": {"text/plain": repr(result)},
                        "metadata": {},
                        "execution_count": self.count,
                    },
                )


class FakeJupyter:
    def __init__(self, token: str = "proxy-token"):
        self.token = token
        self.port = 0
        self.kernels: dict[str, FakeKernel] = {}
        self.files: dict[str, bytes] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self.env: dict[str, str] = {}
        self.executed: list[str] = []
        self.silent: list[str] = []
        self.buffering = True
        self.interrupts = 0
        self._server = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def main(self) -> FakeKernel:
        return next(k for k in self.kernels.values() if "ops" not in k.path)

    def drop_connections(self) -> None:
        """Cut every websocket without a goodbye, like a network failure."""
        for k in self.kernels.values():
            for ws in list(k.sockets.values()):
                ws.transport.abort()

    def helper(self, code: str) -> str:
        """Stand-in for vm_helper.py, which needs Linux."""
        call = code.splitlines()[-1]
        fn = re.search(r"_ns\['(\w+)'\]", call).group(1)
        raw = call.split(".loads(", 1)[1].rsplit("))))", 1)[0]
        kw = json.loads(ast.literal_eval(raw))
        job = self.jobs.get(kw.get("job_id"))
        result: Any = job
        if fn == "start_job":
            self.jobs[kw["job_id"]] = result = {
                "job_id": kw["job_id"],
                "command": kw["command"],
                "status": "running" if "long" in kw["command"] else "exited",
                "exit_code": None if "long" in kw["command"] else 3,
                "elapsed": 1.0,
                "log": "/root/out.log",
                "stdout": "epoch 1",
                "stderr": "a warning" if kw["split_stderr"] else "",
                "truncated": False,
            }
        elif fn == "list_jobs":
            result = list(self.jobs.values())
        elif fn == "stop_job" and job:
            job["status"] = "stopped"
        elif fn == "set_env":
            self.env.update(kw["values"])
            result = sorted(self.env)
        elif fn == "hardware":
            result = "GPU: none"
        return "@@colab-mcp@@" + json.dumps(result)

    def _process_request(self, conn: ServerConnection, req: Request):
        if req.headers.get("X-Colab-Runtime-Proxy-Token") != self.token:
            return Response(403, "Forbidden", Headers([]), b"bad token")
        return None

    async def _handler(self, ws: ServerConnection):
        url = urlsplit(ws.request.path)
        kernel = self.kernels[url.path.split("/")[3]]
        session = parse_qs(url.query)["session_id"][0]
        for data in kernel.buffers.pop(session, []):
            await ws.send(data)
        kernel.sockets[session] = ws
        try:
            async for raw in ws:
                msg = json.loads(raw)
                if msg["header"]["msg_type"] == "execute_request":
                    kernel.requests.put_nowait(msg)
                elif msg["header"]["msg_type"] == "input_reply":
                    kernel.stdin.put_nowait(msg["content"]["value"])
        except ConnectionClosed:
            pass
        finally:
            if kernel.sockets.get(session) is ws:
                del kernel.sockets[session]

    # REST is served through an httpx transport (websockets' process_request can't read bodies)
    def transport(self) -> httpx.MockTransport:
        def handler(req: httpx.Request) -> httpx.Response:
            if req.headers.get("X-Colab-Runtime-Proxy-Token") != self.token:
                return httpx.Response(403, json={"message": "bad token"})
            path = req.url.path
            if path == "/api/sessions":
                if req.method == "POST":
                    k = FakeKernel(self, json.loads(req.content)["path"])
                    self.kernels[k.id] = k
                    return httpx.Response(201, json={"kernel": k.model()})
                return httpx.Response(
                    200,
                    json=[
                        {"path": k.path, "kernel": k.model()}
                        for k in self.kernels.values()
                    ],
                )
            if path.startswith("/api/kernels/"):
                parts = path.split("/")
                k = self.kernels.get(parts[3])
                if k is None:
                    return httpx.Response(404, json={"message": "no kernel"})
                if parts[4:] == ["interrupt"]:
                    self.interrupts += 1
                    if k.running:
                        k.running.cancel()
                    return httpx.Response(204)
                if parts[4:] == ["restart"]:
                    k.ns.clear()
                    if k.running:
                        k.running.cancel()
                return httpx.Response(200, json=k.model())
            if path.startswith("/api/contents"):
                return self._contents(req, path[len("/api/contents") :].strip("/"))
            return httpx.Response(404, json={"message": f"unhandled {path}"})

        return httpx.MockTransport(handler)

    def _contents(self, req: httpx.Request, rel: str) -> httpx.Response:
        if req.method == "GET":
            if rel in self.files:
                data = base64.b64encode(self.files[rel]).decode()
                return httpx.Response(
                    200, json={"type": "file", "format": "base64", "content": data}
                )
            prefix = f"{rel}/" if rel else ""
            inside = {f: b for f, b in self.files.items() if f.startswith(prefix)}
            if not inside and rel not in ("", "content"):
                return httpx.Response(404, json={"message": "nope"})
            content = [
                {"name": f.split("/")[-1], "path": f, "type": "file", "size": len(b)}
                for f, b in inside.items()
            ]
            return httpx.Response(200, json={"type": "directory", "content": content})
        if req.method == "PUT":
            body = json.loads(req.content)
            if body["type"] == "file":
                self.files[rel] = base64.b64decode(body["content"])
            return httpx.Response(201, json={"path": rel})
        return httpx.Response(204 if self.files.pop(rel, None) is not None else 404)

    async def __aenter__(self):
        self._server = await serve(
            self._handler, "127.0.0.1", 0, process_request=self._process_request
        )
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        for k in self.kernels.values():
            k.worker.cancel()
            if k.running:
                k.running.cancel()
        self._server.close()
        await self._server.wait_closed()


class FakeColabApi:
    """Handler for the colaboratory.googleapis.com endpoints."""

    def __init__(self, jupyter_url: str, token: str = "proxy-token"):
        self.jupyter_url = jupyter_url
        self.token = token
        self.runtimes: dict[str, dict[str, Any]] = {}
        self.specs = [
            {
                "eligible": True,
                "key": {
                    "variant": "VARIANT_CPU",
                    "accelerator": "NONE",
                    "shape": "SHAPE_STANDARD",
                },
            },
            {
                "eligible": True,
                "key": {
                    "variant": "VARIANT_GPU",
                    "accelerator": "T4",
                    "shape": "SHAPE_STANDARD",
                },
            },
            {
                "eligible": False,
                "key": {
                    "variant": "VARIANT_GPU",
                    "accelerator": "A100",
                    "shape": "SHAPE_HIGHMEM",
                },
            },
        ]
        self.create_error: dict[str, Any] | None = None
        self.http_error: tuple[int, dict[str, Any]] | None = None
        self.calls: list[str] = []

    def _runtime(self, rid: str, key: dict[str, str]) -> dict[str, Any]:
        exp = (
            (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1))
            .isoformat()
            .replace("+00:00", "Z")
        )
        return {
            "name": f"runtimes/{rid}",
            "runtimeSpec": {"key": key, "eligible": True},
            "connectionInfo": {
                "url": self.jupyter_url,
                "token": self.token,
                "endpoint": "ep",
                "expireTime": exp,
            },
        }

    def transport(self) -> httpx.MockTransport:
        def handler(req: httpx.Request) -> httpx.Response:
            path = req.url.path
            self.calls.append(f"{req.method} {path}")
            if self.http_error:
                code, body = self.http_error
                return httpx.Response(code, json=body)
            if path == "/v1beta/runtimespecs":
                return httpx.Response(200, json={"runtimeSpecs": self.specs})
            if path == "/v1beta/runtimes" and req.method == "POST":
                if self.create_error:
                    return httpx.Response(
                        200,
                        json={
                            "name": "operations/op1",
                            "done": True,
                            "error": self.create_error,
                        },
                    )
                key = json.loads(req.content)["runtimeSpec"]
                if "key" in key:  # mirror the real API's 400
                    return httpx.Response(
                        400,
                        json={
                            "error": {
                                "code": 400,
                                "status": "INVALID_ARGUMENT",
                                "message": 'Unknown name "key" at runtime.runtime_spec',
                            }
                        },
                    )
                rid = "rt" + uuid.uuid4().hex[:6]
                self.runtimes[rid] = self._runtime(rid, key)
                return httpx.Response(
                    200, json={"name": f"operations/{rid}", "done": False}
                )
            if path.startswith("/v1/operations/") and path.endswith(":wait"):
                rid = path.split("/")[-1].split(":")[0]
                return httpx.Response(
                    200,
                    json={
                        "name": f"operations/{rid}",
                        "done": True,
                        "response": self.runtimes[rid],
                    },
                )
            if path == "/v1beta/runtimes" and req.method == "GET":
                return httpx.Response(
                    200, json={"runtimes": list(self.runtimes.values())}
                )
            if path.startswith("/v1beta/runtimes/"):
                rid = path.split("/")[-1]
                if req.method == "DELETE":
                    self.runtimes.pop(rid, None)
                    return httpx.Response(200, json={})
                if rid in self.runtimes:
                    return httpx.Response(200, json=self.runtimes[rid])
                return httpx.Response(
                    404,
                    json={
                        "error": {"code": 404, "status": "NOT_FOUND", "message": "gone"}
                    },
                )
            if path == "/v1beta/subscription":
                return httpx.Response(200, json={"tier": "SUBSCRIPTION_TIER_FREE"})
            return httpx.Response(
                404, json={"error": {"code": 404, "message": f"unhandled {path}"}}
            )

        return httpx.MockTransport(handler)


class FakeCreds:
    token = "access-token"
    valid = True
    quota_project_id = None

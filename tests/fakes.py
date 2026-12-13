"""Test doubles: a fake Colab API (httpx MockTransport) and a fake Jupyter server.

The fake Jupyter server is a real websockets server on localhost: REST calls are
answered from `process_request`, and /api/kernels/<id>/channels speaks the Jupyter
messaging protocol, exec()-ing code in-process with stdout captured.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import datetime as dt
import io
import json
import traceback
import uuid
from http import HTTPStatus
from typing import Any

import httpx
from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.http11 import Request, Response

PNG_1PX = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
        "1f15c4890000000d49444154789c6300010000000500010d0a2db40000000049454e44ae426082"
    )
).decode()


class FakeJupyter:
    def __init__(self, token: str = "proxy-token"):
        self.token = token
        self.port = 0
        self.kernels: dict[str, dict[str, Any]] = {}
        self.sessions: list[dict[str, Any]] = []
        self.files: dict[str, bytes] = {}
        self.interrupts = 0
        self.restarts = 0
        self._server = None
        self._ns: dict[str, Any] = {}
        self._count = 0
        self._running: asyncio.Task | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _json(self, status: int, body: Any) -> Response:
        data = json.dumps(body).encode()
        return Response(
            status,
            HTTPStatus(status).phrase,
            Headers(
                [
                    ("Content-Type", "application/json"),
                    ("Content-Length", str(len(data))),
                ]
            ),
            data,
        )

    def _process_request(self, conn: ServerConnection, req: Request):
        if req.headers.get("X-Colab-Runtime-Proxy-Token") != self.token:
            return self._json(403, {"message": "bad token"})
        path = req.path.split("?")[0]
        if path.endswith("/channels"):
            return None  # websocket upgrade
        return self._json(404, {"message": f"use the httpx transport for {path}"})

    # REST is served through an httpx transport (websockets' process_request can't read bodies)
    def transport(self) -> httpx.MockTransport:
        def handler(req: httpx.Request) -> httpx.Response:
            if req.headers.get("X-Colab-Runtime-Proxy-Token") != self.token:
                return httpx.Response(403, json={"message": "bad token"})
            path = req.url.path
            if path == "/api/sessions" and req.method == "GET":
                return httpx.Response(200, json=self.sessions)
            if path == "/api/sessions" and req.method == "POST":
                body = json.loads(req.content)
                kid = uuid.uuid4().hex
                self.kernels[kid] = {"id": kid}
                self.sessions.append({"path": body["path"], "kernel": {"id": kid}})
                return httpx.Response(201, json={"kernel": {"id": kid}})
            if path.startswith("/api/kernels/"):
                parts = path.split("/")
                kid = parts[3]
                if kid not in self.kernels:
                    return httpx.Response(404, json={"message": "no kernel"})
                if len(parts) == 4:
                    return httpx.Response(200, json=self.kernels[kid])
                if parts[4] == "interrupt":
                    self.interrupts += 1
                    if self._running:
                        self._running.cancel()
                    return httpx.Response(204)
                if parts[4] == "restart":
                    self.restarts += 1
                    self._ns.clear()
                    return httpx.Response(200, json=self.kernels[kid])
            if path.startswith("/api/contents"):
                rel = path[len("/api/contents") :].strip("/")
                if req.method == "GET":
                    if rel in ("", "content") or any(
                        f.startswith(rel + "/") for f in self.files
                    ):
                        prefix = (rel + "/") if rel else ""
                        content = [
                            {
                                "name": f.split("/")[-1],
                                "path": f,
                                "type": "file",
                                "size": len(b),
                            }
                            for f, b in self.files.items()
                            if f.startswith(prefix)
                        ]
                        return httpx.Response(
                            200, json={"type": "directory", "content": content}
                        )
                    if rel in self.files:
                        return httpx.Response(
                            200,
                            json={
                                "type": "file",
                                "format": "base64",
                                "content": base64.b64encode(self.files[rel]).decode(),
                            },
                        )
                    return httpx.Response(404, json={"message": "nope"})
                if req.method == "PUT":
                    body = json.loads(req.content)
                    if body["type"] == "file":
                        self.files[rel] = base64.b64decode(body["content"])
                    return httpx.Response(201, json={"path": rel})
                if req.method == "DELETE":
                    if rel in self.files:
                        del self.files[rel]
                        return httpx.Response(204)
                    return httpx.Response(404)
            if path == "/api/colab/resources":
                return httpx.Response(200, json={"memory": {}})
            return httpx.Response(
                404, json={"message": f"unhandled {req.method} {path}"}
            )

        return httpx.MockTransport(handler)

    async def _send(self, ws, parent, msg_type, content, channel="iopub"):
        await ws.send(
            json.dumps(
                {
                    "header": {"msg_id": uuid.uuid4().hex, "msg_type": msg_type},
                    "parent_header": parent["header"],
                    "metadata": {},
                    "content": content,
                    "channel": channel,
                    "msg_type": msg_type,
                }
            )
        )

    async def _execute(self, ws, msg):
        code = msg["content"]["code"]
        self._count += 1
        n = self._count
        await self._send(ws, msg, "status", {"execution_state": "busy"})
        await self._send(ws, msg, "execute_input", {"code": code, "execution_count": n})
        status = "ok"
        try:
            if code.startswith("SLEEP "):
                await asyncio.sleep(float(code.split()[1]))
                await self._send(
                    ws, msg, "stream", {"name": "stdout", "text": "woke up\n"}
                )
            elif code == "PLOT":
                await self._send(
                    ws,
                    msg,
                    "display_data",
                    {
                        "data": {"image/png": PNG_1PX, "text/plain": "<Figure>"},
                        "metadata": {},
                    },
                )
            elif code == "DRIVE":
                await self._send(ws, msg, "colab_request", {"request": "auth"})
                await asyncio.sleep(30)
            else:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    try:
                        result = eval(compile(code, "<cell>", "eval"), self._ns)
                    except SyntaxError:
                        exec(compile(code, "<cell>", "exec"), self._ns)
                        result = None
                if buf.getvalue():
                    await self._send(
                        ws, msg, "stream", {"name": "stdout", "text": buf.getvalue()}
                    )
                if result is not None:
                    await self._send(
                        ws,
                        msg,
                        "execute_result",
                        {
                            "data": {"text/plain": repr(result)},
                            "metadata": {},
                            "execution_count": n,
                        },
                    )
        except asyncio.CancelledError:
            status = "error"
            await self._send(
                ws,
                msg,
                "error",
                {
                    "ename": "KeyboardInterrupt",
                    "evalue": "",
                    "traceback": ["\x1b[31mKeyboardInterrupt\x1b[0m"],
                },
            )
        except Exception as e:
            status = "error"
            tb = [
                "\x1b[0;31m" + line + "\x1b[0m"
                for line in traceback.format_exception(e)
            ]
            await self._send(
                ws,
                msg,
                "error",
                {"ename": type(e).__name__, "evalue": str(e), "traceback": tb},
            )
        await self._send(
            ws,
            msg,
            "execute_reply",
            {"status": status, "execution_count": n},
            channel="shell",
        )
        await self._send(ws, msg, "status", {"execution_state": "idle"})

    async def _handler(self, ws: ServerConnection):
        async for raw in ws:
            msg = json.loads(raw)
            if msg["header"]["msg_type"] == "execute_request":
                self._running = asyncio.create_task(self._execute(ws, msg))
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.shield(self._running)

    async def __aenter__(self):
        self._server = await serve(
            self._handler, "127.0.0.1", 0, process_request=self._process_request
        )
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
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
                return httpx.Response(
                    200, json={"subscriptionTier": "SUBSCRIPTION_TIER_FREE"}
                )
            return httpx.Response(
                404, json={"error": {"code": 404, "message": f"unhandled {path}"}}
            )

        return httpx.MockTransport(handler)


class FakeCreds:
    token = "access-token"
    valid = True
    quota_project_id = None

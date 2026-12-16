"""Shell commands and background jobs, run beside the main kernel.

They go through a second, helper kernel on the same VM, so they work while the main
kernel is busy and never touch its variables. See vm_helper.py for the VM side.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from colab_mcp import vm_helper
from colab_mcp.errors import ColabMCPError, Stage
from colab_mcp.kernel import OPS_SESSION_PATH, Execution, KernelConnection
from colab_mcp.outputs import error_summary

if TYPE_CHECKING:
    from colab_mcp.runtime import RuntimeManager

log = logging.getLogger(__name__)

MARK = "@@colab-mcp@@"
CALL_TIMEOUT = 40.0
ENV_FILE = f"{vm_helper.ROOT}/env.json"
# Loads set_env variables into the main kernel without leaving names behind.
ENV_PRELUDE = (
    f"__import__('os').path.exists({ENV_FILE!r}) and __import__('os').environ.update("
    f"__import__('json').loads(__import__('pathlib').Path({ENV_FILE!r}).read_text()))"
)


class Ops:
    def __init__(self, manager: "RuntimeManager"):
        self.manager = manager
        self._kernel: KernelConnection | None = None
        self._lock = asyncio.Lock()
        self._source = Path(vm_helper.__file__).read_text(encoding="utf-8")

    async def close(self) -> None:
        kernel, self._kernel = self._kernel, None
        if kernel:
            await kernel.close(("lost", "The runtime connection was closed."))

    async def _connect(self) -> KernelConnection:
        server = self.manager.server
        if server is None:
            raise ColabMCPError(
                Stage.RUNTIME, "No runtime is connected.", fix="Call `start_runtime`."
            )
        k = self._kernel
        if k and k.connected and k.server is server:
            return k
        await self.close()
        k = KernelConnection(
            server, await server.get_or_create_kernel(OPS_SESSION_PATH)
        )
        await k.connect()
        self._kernel = k
        return k

    async def call(self, fn: str, **kwargs: Any) -> Any:
        """Run a vm_helper function on the VM. All of them are safe to repeat."""
        # a fresh namespace per call, so nothing depends on the helper kernel's state
        code = (
            f"_ns = {{'__name__': 'colab_mcp_helper'}}; exec({self._source!r}, _ns)\n"
            f"print({MARK!r} + __import__('json').dumps("
            f"_ns[{fn!r}](**__import__('json').loads({json.dumps(kwargs)!r}))))"
        )
        async with self._lock:
            for attempt in (1, 2):
                kernel = await self._connect()
                ex = kernel.submit(Execution(code=code, store_history=False))
                try:
                    await asyncio.wait_for(ex.done.wait(), CALL_TIMEOUT)
                except TimeoutError:
                    ex.status = "lost"
                if ex.status in ("ok", "error") or attempt == 2:
                    break
                await self.close()
        if ex.status == "ok":
            text = "".join(
                o["text"] for o in ex.outputs if o["output_type"] == "stream"
            )
            if MARK in text:
                return json.loads(text.split(MARK, 1)[1].splitlines()[0])
        raise ColabMCPError(
            Stage.EXECUTION,
            f"The helper on the runtime couldn't complete '{fn}': "
            f"{error_summary(ex.outputs) or 'no answer'}.",
            fix="Retry once. If it persists, call `status` to check the runtime is still alive.",
        )

    async def wait_job(self, job_id: str, wait: float, lines: int) -> dict[str, Any]:
        """Poll until the job ends or `wait` seconds pass."""
        loop = asyncio.get_running_loop()
        deadline, pause = loop.time() + wait, 0.3
        while True:
            job = await self.call("view_job", job_id=job_id, lines=lines)
            if job is None:
                raise ColabMCPError(
                    Stage.EXECUTION,
                    f"No job '{job_id}' on this runtime.",
                    fix="Call `list_jobs`. Jobs disappear when their runtime is stopped or replaced.",
                )
            left = deadline - loop.time()
            if job["status"] != "running" or left <= 0:
                return job
            await asyncio.sleep(min(pause, left))
            pause = min(pause * 1.5, 3.0)

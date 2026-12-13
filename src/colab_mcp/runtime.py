"""Owns the Colab runtime (VM) + kernel lifecycle so tools can just say "run this"."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
from collections import OrderedDict
from typing import Any

from colab_mcp.api import ColabApi, Runtime, RuntimeSpec, norm_accel
from colab_mcp.auth import AuthManager
from colab_mcp.config import Settings
from colab_mcp.errors import ColabMCPError, RuntimeNotFoundError, Stage
from colab_mcp.kernel import Execution, JupyterServer, KernelConnection

log = logging.getLogger(__name__)

REFRESH_BUFFER = dt.timedelta(minutes=5)
RETRY_DELAY = 30.0
MAX_TRACKED_EXECUTIONS = 50

GPU_NAMES = {"T4", "L4", "A100", "H100", "G4", "V100", "P100", "K80"}


def guess_spec(accelerator: str, high_ram: bool) -> RuntimeSpec:
    acc = norm_accel(accelerator)
    if acc == "NONE":
        variant = "VARIANT_CPU"
    elif acc in GPU_NAMES or acc.startswith(("A", "H", "L", "T", "G")):
        variant = "VARIANT_GPU"
    else:
        variant = "VARIANT_TPU"
    return RuntimeSpec(
        variant=variant,
        accelerator=acc,
        shape="SHAPE_HIGHMEM" if high_ram else "SHAPE_STANDARD",
    )


class RuntimeManager:
    def __init__(self, settings: Settings, auth: AuthManager, api: ColabApi):
        self.settings = settings
        self.auth = auth
        self.api = api
        self.runtime: Runtime | None = None
        self.server: JupyterServer | None = None
        self.kernel: KernelConnection | None = None
        self.kernel_id: str | None = None
        self.phase = "not started"
        self.last_error: str | None = None
        self.executions: OrderedDict[str, Execution] = OrderedDict()
        self._lock = asyncio.Lock()
        self._refresh_task: asyncio.Task | None = None
        self._bg_start: asyncio.Task | None = None
        self.jupyter_transport = (
            None  # test hook: httpx transport for the runtime's REST API
        )

    # ------------------------------------------------------------- state file

    def _save_state(self) -> None:
        self.settings.ensure_dirs()
        data = {
            "runtime": self.runtime.name if self.runtime else None,
            "kernel_id": self.kernel_id,
        }
        self.settings.state_path.write_text(json.dumps(data), encoding="utf-8")

    def _load_state(self) -> dict[str, Any]:
        try:
            return json.loads(self.settings.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    # --------------------------------------------------------------- specs

    async def resolve_spec(
        self, accelerator: str | None, high_ram: bool | None
    ) -> RuntimeSpec:
        acc = norm_accel(
            accelerator
            if accelerator is not None
            else self.settings.default_accelerator
        )
        hr = self.settings.default_high_ram if high_ram is None else high_ram
        try:
            specs = await self.api.list_runtime_specs()
        except ColabMCPError as e:
            if e.stage == Stage.AUTH:
                raise
            log.warning("couldn't list runtime specs, guessing: %s", e)
            return guess_spec(acc, hr)
        if not specs:
            return guess_spec(acc, hr)
        want_shape = "SHAPE_HIGHMEM" if hr else "SHAPE_STANDARD"
        matches = [s for s in specs if norm_accel(s.accelerator) == acc]
        if not matches:
            avail = sorted({s.label() for s in specs if s.eligible})
            raise ColabMCPError(
                Stage.RUNTIME,
                f"'{accelerator}' is not a Colab runtime type.",
                fix=f"Pick one of: {', '.join(avail) or '(none available)'} - or call `list_runtime_types`.",
            )
        exact = [s for s in matches if s.shape == want_shape]
        spec = (exact or matches)[0]
        if not spec.eligible:
            eligible = sorted({s.label() for s in specs if s.eligible})
            raise ColabMCPError(
                Stage.RUNTIME,
                f"Your account isn't eligible for {spec.label()} right now.",
                fix="That usually needs Colab Pro/Pro+ or compute units (https://colab.research.google.com/signup). "
                f"Available to you: {', '.join(eligible) or 'none'}.",
            )
        if not exact and hr:
            log.info("High-RAM not offered for %s, using %s", acc, spec.label())
        return spec

    # ------------------------------------------------------------ lifecycle

    @property
    def ready(self) -> bool:
        return (
            self.runtime is not None
            and self.kernel is not None
            and self.kernel.connected
        )

    async def ensure_ready(
        self,
        accelerator: str | None = None,
        high_ram: bool | None = None,
        interactive: bool = True,
    ) -> KernelConnection:
        """Return a connected kernel, creating/reconnecting the runtime as needed."""
        if self.ready and accelerator is None and high_ram is None:
            return self.kernel  # type: ignore[return-value]
        async with self._lock:
            try:
                return await self._ensure_ready_locked(
                    accelerator, high_ram, interactive
                )
            except ColabMCPError as e:
                self.phase = "error"
                self.last_error = str(e)
                raise
            except Exception as e:
                self.phase = "error"
                self.last_error = repr(e)
                log.exception("unexpected error while starting runtime")
                raise ColabMCPError(
                    Stage.RUNTIME,
                    "Unexpected error while starting the runtime.",
                    fix=f"Check the log in {self.settings.log_dir} and retry.",
                    details=repr(e),
                ) from e

    async def _ensure_ready_locked(
        self, accelerator, high_ram, interactive
    ) -> KernelConnection:
        if self.ready and accelerator is None and high_ram is None:
            return self.kernel  # type: ignore[return-value]

        self.phase = "signing in"
        await self.auth.get_credentials(interactive=interactive)

        # 1. reuse the runtime we had (this process, or a previous one via state.json)
        if self.runtime is None:
            saved = self._load_state().get("runtime")
            if saved:
                self.phase = "reconnecting to previous runtime"
                try:
                    self.runtime = await self.api.get_runtime(saved)
                    log.info("reusing runtime %s from previous session", saved)
                except RuntimeNotFoundError:
                    log.info("previous runtime %s is gone", saved)
                    self.runtime = None

        # 2. if the caller asked for a specific type and the current one differs, don't silently reuse
        if self.runtime is not None and (
            accelerator is not None or high_ram is not None
        ):
            want = await self.resolve_spec(accelerator, high_ram)
            have = self.runtime.spec
            if have and (
                norm_accel(have.accelerator) != norm_accel(want.accelerator)
                or have.shape != want.shape
            ):
                raise ColabMCPError(
                    Stage.RUNTIME,
                    f"A {have.label()} runtime is already running; you asked for {want.label()}.",
                    fix="Call `change_runtime_type` to switch (this restarts Python and loses variables), "
                    "or call `start_runtime` without arguments to keep using the current one.",
                )

        # 3. create one
        if self.runtime is None:
            spec = await self.resolve_spec(accelerator, high_ram)
            self.phase = f"creating {spec.label()} runtime (can take up to ~3 min)"
            self.runtime = await self.api.create_runtime(spec)
            self.kernel_id = None
            log.info("created runtime %s", self.runtime.name)

        self._save_state()
        await self._connect_kernel()
        self._start_refresh_loop()
        self.phase = "ready"
        self.last_error = None
        return self.kernel  # type: ignore[return-value]

    async def _refresh_connection(self) -> None:
        assert self.runtime is not None
        self.runtime = await self.api.get_runtime(self.runtime.name)
        if self.server and self.runtime.connection:
            self.server.token = self.runtime.connection.token
            self.server.base_url = self.runtime.connection.url

    async def _connect_kernel(self) -> None:
        assert self.runtime is not None
        conn = self.runtime.connection
        exp = conn.expire_time if conn else None
        if conn is None or (
            exp and exp - dt.datetime.now(dt.timezone.utc) < REFRESH_BUFFER
        ):
            await self._refresh_connection()
            conn = self.runtime.connection
        if conn is None:
            raise ColabMCPError(
                Stage.RUNTIME,
                "The runtime exists but Colab didn't return connection details for it yet.",
                fix="Wait a few seconds and retry `start_runtime`.",
            )

        if self.server is None:
            self.server = JupyterServer(
                conn.url, conn.token, transport=self.jupyter_transport
            )
        else:
            self.server.base_url, self.server.token = conn.url, conn.token

        if self.kernel is not None and self.kernel.connected:
            return

        self.phase = "connecting to the Python kernel"
        for attempt in (1, 2):
            try:
                if not self.kernel_id or not await self.server.kernel_alive(
                    self.kernel_id
                ):
                    self.kernel_id = await self.server.get_or_create_kernel()
                if self.kernel is None or self.kernel.kernel_id != self.kernel_id:
                    if self.kernel:
                        await self.kernel.close()
                    self.kernel = KernelConnection(self.server, self.kernel_id)
                    self.kernel.on_colab_request = self._on_colab_request
                await self.kernel.connect()
                break
            except ColabMCPError:
                if attempt == 2:
                    raise
                # token may have just rotated, or runtime got recycled: refresh once
                try:
                    await self._refresh_connection()
                except RuntimeNotFoundError:
                    self._forget_runtime()
                    raise ColabMCPError(
                        Stage.RUNTIME,
                        "The runtime was shut down by Colab (idle timeout or usage limit).",
                        fix="Call `start_runtime` to get a new one. Variables from the old one are lost.",
                    )
        self._save_state()

    def _on_colab_request(self, ex: Execution, msg: dict[str, Any]) -> None:
        kind = (msg.get("metadata") or {}).get("colab_request_type") or (
            msg.get("content") or {}
        ).get("request", {})
        ex.notes.append(
            f"This code asked the Colab browser UI for something ({kind}) - e.g. drive.mount() or "
            "google.colab.auth - which needs the Colab web page and isn't available headlessly. "
            "The cell was interrupted. Use `upload_file`/`download_file` instead of Drive, or "
            "authenticate with a service-account key file."
        )
        asyncio.get_running_loop().create_task(self._safe_interrupt())

    async def _safe_interrupt(self) -> None:
        try:
            if self.server and self.kernel_id:
                await self.server.interrupt(self.kernel_id)
        except ColabMCPError as e:
            log.warning("auto-interrupt failed: %s", e)

    def _forget_runtime(self) -> None:
        self.runtime = None
        self.kernel_id = None
        if self.kernel:
            asyncio.get_running_loop().create_task(self.kernel.close())
        self.kernel = None
        self.phase = "runtime was reclaimed by Colab"
        self._save_state()

    # ---------------------------------------------------------- token refresh

    def _start_refresh_loop(self) -> None:
        if self._refresh_task is None or self._refresh_task.done():
            self._refresh_task = asyncio.create_task(
                self._refresh_loop(), name="colab-token-refresh"
            )

    async def _refresh_loop(self) -> None:
        while self.runtime is not None:
            conn = self.runtime.connection
            if conn and conn.expire_time:
                delay = (
                    conn.expire_time - REFRESH_BUFFER - dt.datetime.now(dt.timezone.utc)
                ).total_seconds()
                delay = max(delay, 5.0)
            else:
                delay = 600.0
            await asyncio.sleep(delay)
            if self.runtime is None:
                return
            try:
                await self._refresh_connection()
                log.info("refreshed runtime proxy token")
            except RuntimeNotFoundError:
                log.warning("runtime disappeared during refresh")
                self._forget_runtime()
                return
            except ColabMCPError as e:
                log.warning("token refresh failed, retrying in %ss: %s", RETRY_DELAY, e)
                self.last_error = f"token refresh failed: {e}"
                await asyncio.sleep(RETRY_DELAY)

    # --------------------------------------------------------------- actions

    def start_in_background(self) -> None:
        if self._bg_start and not self._bg_start.done():
            return

        async def _run():
            try:
                await self.ensure_ready(interactive=False)
            except ColabMCPError as e:
                log.warning("background runtime start failed: %s", e)

        self._bg_start = asyncio.create_task(_run(), name="colab-eager-start")

    async def stop(self) -> str | None:
        async with self._lock:
            if self._refresh_task:
                self._refresh_task.cancel()
                self._refresh_task = None
            if self.kernel:
                await self.kernel.close()
            self.kernel = None
            name = (
                self.runtime.name if self.runtime else self._load_state().get("runtime")
            )
            if name:
                await self.api.delete_runtime(name)
            self.runtime = None
            self.kernel_id = None
            if self.server:
                await self.server.aclose()
                self.server = None
            self.phase = "stopped"
            self._save_state()
            return name

    async def change_type(self, accelerator: str, high_ram: bool | None) -> RuntimeSpec:
        spec = await self.resolve_spec(
            accelerator, high_ram
        )  # validate before tearing anything down
        await self.stop()
        await self.ensure_ready(accelerator=spec.accelerator, high_ram=spec.high_ram)
        return spec

    async def restart_kernel(self) -> None:
        await self.ensure_ready()
        assert self.server and self.kernel_id
        await self.server.restart(self.kernel_id)
        if self.kernel:
            await self.kernel.close()
        self.kernel = KernelConnection(self.server, self.kernel_id)
        self.kernel.on_colab_request = self._on_colab_request
        await self.kernel.connect()

    async def interrupt(self) -> None:
        if not (self.server and self.kernel_id):
            raise ColabMCPError(
                Stage.KERNEL, "No kernel is running, nothing to interrupt."
            )
        await self.server.interrupt(self.kernel_id)

    async def execute(self, code: str) -> Execution:
        kernel = await self.ensure_ready()
        try:
            ex = await kernel.execute(code)
        except ColabMCPError:
            # one transparent reconnect (e.g. websocket idled out)
            await self._lock.acquire()
            try:
                await self._connect_kernel()
            finally:
                self._lock.release()
            ex = await self.kernel.execute(code)  # type: ignore[union-attr]
        self.executions[ex.id] = ex
        while len(self.executions) > MAX_TRACKED_EXECUTIONS:
            self.executions.popitem(last=False)
        return ex

    async def shutdown(self) -> None:
        if self._refresh_task:
            self._refresh_task.cancel()
        if self.settings.stop_on_exit and self.runtime:
            try:
                await self.stop()
                return
            except ColabMCPError as e:
                log.warning("couldn't stop runtime on exit: %s", e)
        if self.kernel:
            await self.kernel.close()
        if self.server:
            await self.server.aclose()

    def describe(self) -> str:
        lines = [f"Runtime phase: {self.phase}"]
        if self.runtime:
            spec = self.runtime.spec.label() if self.runtime.spec else "unknown type"
            lines.append(f"Runtime: {self.runtime.name} ({spec})")
            if self.runtime.connection and self.runtime.connection.expire_time:
                lines.append(
                    f"Connection token valid until: {self.runtime.connection.expire_time.isoformat()}"
                )
        else:
            lines.append(
                "Runtime: none (one is created automatically when you run code)"
            )
        if self.kernel:
            lines.append(
                f"Kernel: {self.kernel_id} - {'connected' if self.kernel.connected else 'disconnected'}, "
                f"state={self.kernel.kernel_state}"
            )
            if self.kernel.last_disconnect_reason:
                lines.append(f"Last disconnect: {self.kernel.last_disconnect_reason}")
        running = [e for e in self.executions.values() if not e.done.is_set()]
        if running:
            lines.append(
                "Running executions: "
                + ", ".join(f"{e.id} ({e.elapsed:.0f}s)" for e in running)
            )
        if self.last_error:
            lines.append(f"Last error: {self.last_error}")
        return "\n".join(lines)

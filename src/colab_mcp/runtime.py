"""Owns the Colab runtime (VM) + kernel lifecycle so tools can just say "run this"."""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
from collections import OrderedDict
from typing import Any, Callable

from colab_mcp.api import ColabApi, Runtime, RuntimeSpec, norm_accel
from colab_mcp.auth import AuthManager
from colab_mcp.config import Settings
from colab_mcp.errors import ColabMCPError, RuntimeNotFoundError, Stage
from colab_mcp.jobs import ENV_PRELUDE, Ops
from colab_mcp.journal import Journal, read_json, write_json
from colab_mcp.kernel import Execution, JupyterServer, KernelConnection

log = logging.getLogger(__name__)

REFRESH_BUFFER = dt.timedelta(minutes=5)
RETRY_DELAY = 30.0
MAX_TRACKED_EXECUTIONS = 50
JOURNAL_DELAY = 1.0  # batch output into at most one disk write per second
RECONNECT_DELAYS = (0, 2, 5, 10, 20, 30, 60, 60, 60, 60)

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
        self._reconnect_task: asyncio.Task | None = None
        self._dirty: dict[str, Execution] = {}
        self._flush_handle: asyncio.TimerHandle | None = None
        self.journal = Journal(settings.home)
        self.ops = Ops(self)
        self.origin = ""  # how we got the current runtime: created / reattached / ...
        self.kernel_note: str | None = None
        self.on_execution_done: Callable[[Execution], Any] | None = None
        self.jupyter_transport = (
            None  # test hook: httpx transport for the runtime's REST API
        )

    # ------------------------------------------------------------- state file

    def _save_state(self) -> None:
        write_json(
            self.settings.state_path,
            {
                "runtime": self.runtime.name if self.runtime else None,
                "kernel_id": self.kernel_id,
            },
        )

    def _load_state(self) -> dict[str, Any]:
        return read_json(self.settings.state_path)

    # ------------------------------------------------------------- journaling

    def _on_change(self, ex: Execution) -> None:
        if ex.finished_at:
            if self.on_execution_done:
                self.on_execution_done(ex)
            self._dirty.pop(ex.id, None)
            self.journal.save(ex.to_record())
            return
        if not ex.acked:  # queued / being sent: must be on disk right away
            self.journal.save(ex.to_record())
            return
        self._dirty[ex.id] = ex
        if self._flush_handle is None:
            self._flush_handle = asyncio.get_running_loop().call_later(
                JOURNAL_DELAY, self._flush_journal
            )

    def _flush_journal(self) -> None:
        self._flush_handle = None
        dirty, self._dirty = self._dirty, {}
        for ex in dirty.values():
            self.journal.save(ex.to_record())

    def _track(self, ex: Execution) -> None:
        self.executions[ex.id] = ex
        while len(self.executions) > MAX_TRACKED_EXECUTIONS:
            oldest = next(iter(self.executions.values()))
            if not oldest.done.is_set():
                break
            self.executions.popitem(last=False)

    def find_execution(self, execution_id: str) -> tuple[Execution | None, bool]:
        """(execution, live). Not live = only known from disk."""
        if execution_id in self.executions:
            return self.executions[execution_id], True
        record = self.journal.load(execution_id)
        return (Execution.from_record(record), False) if record else (None, False)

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
        await self._restore_runtime()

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
            self.origin = "created a new runtime"
            log.info("created runtime %s", self.runtime.name)

        return await self._finish_attach()

    async def _restore_runtime(self) -> None:
        if self.runtime is not None:
            return
        saved = self._load_state().get("runtime")
        if not saved:
            return
        self.phase = "reconnecting to previous runtime"
        try:
            self.runtime = await self.api.get_runtime(saved)
            self.origin = "reattached to the runtime from before"
            log.info("reusing runtime %s from previous session", saved)
        except RuntimeNotFoundError:
            log.info("previous runtime %s is gone", saved)
            self._save_state()

    async def _finish_attach(self) -> KernelConnection:
        # saved before connecting: if we're killed now, the next process still finds it
        self.kernel_id = self.kernel_id or self._load_state().get("kernel_id")
        self._save_state()
        await self._connect_kernel()
        self._start_refresh_loop()
        self.phase = "ready"
        self.last_error = None
        return self.kernel  # type: ignore[return-value]

    async def reattach(self) -> bool:
        """Reconnect to the runtime we were using, if it still exists. Never creates one."""
        if self.ready:
            return True
        async with self._lock:
            if self.ready:
                return True
            if self.runtime is None and not self._load_state().get("runtime"):
                return False
            await self.auth.get_credentials(interactive=False)
            await self._restore_runtime()
            if self.runtime is None:
                self.phase = "the previous runtime no longer exists"
                return False
            await self._finish_attach()
            return True

    async def attach(self, runtime_id: str) -> None:
        """Switch to a specific existing runtime."""
        name = "runtimes/" + runtime_id.rsplit("/", 1)[-1]
        async with self._lock:
            if self.ready and self.runtime and self.runtime.name == name:
                return
            runtime = await self.api.get_runtime(name)  # raises if it doesn't exist
            await self._disconnect(("lost", "Switched to another runtime."))
            self.runtime, self.kernel_id = runtime, None
            self.origin = "attached to an existing runtime"
            self._save_state()
            await self._finish_attach()

    async def _disconnect(self, pending: tuple[str, str] | None) -> None:
        for task in (self._refresh_task, self._reconnect_task):
            if task and task is not asyncio.current_task():
                task.cancel()
        self._refresh_task = self._reconnect_task = None
        if self.kernel:
            await self.kernel.close(pending)
        self.kernel = None
        await self.ops.close()
        if self.server:
            await self.server.aclose()
        self.server = None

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
                await self._open_kernel()
                break
            except ColabMCPError:
                if attempt == 2:
                    raise
                # token may have just rotated, or runtime got recycled: refresh once
                try:
                    await self._refresh_connection()
                except RuntimeNotFoundError:
                    await self._forget_runtime()
                    raise ColabMCPError(
                        Stage.RUNTIME,
                        "The runtime was shut down by Colab (idle timeout or usage limit).",
                        fix="Call `start_runtime` to get a new one. Variables, files and jobs from the old one are lost.",
                    )
        self._save_state()

    async def _open_kernel(self) -> None:
        assert self.server and self.runtime
        server, before = self.server, self.kernel_id
        if not before or await server.kernel_info(before) is None:
            self.kernel_id = await server.get_or_create_kernel()
        assert self.kernel_id
        if before and before != self.kernel_id:
            self.kernel_note = "The Python kernel was replaced, so earlier variables are gone (files remain)."
        if self.kernel and self.kernel.kernel_id != self.kernel_id:
            await self.kernel.close(("lost", "The Python kernel no longer exists."))
            self.kernel = None
        if self.kernel is None:
            session = self.journal.claim_session(self.runtime.name, self.kernel_id)
            self.kernel = self._new_kernel(session)
            self._resume_unfinished(self.kernel)
        await self.kernel.connect()
        if self.kernel.kernel_state == "unknown":
            info = await server.kernel_info(self.kernel_id) or {}
            if self.kernel.kernel_state == "unknown":
                self.kernel.kernel_state = info.get("execution_state", "unknown")

    def _new_kernel(self, session_id: str | None) -> KernelConnection:
        assert self.server and self.kernel_id
        kernel = KernelConnection(self.server, self.kernel_id, session_id)
        kernel.on_change = self._on_change
        kernel.on_disconnect = self._on_disconnect
        kernel.prelude = ENV_PRELUDE
        return kernel

    def _resume_unfinished(self, kernel: KernelConnection) -> None:
        """Pick up what a previous server process was running on this session."""
        for record in self.journal.unfinished():
            ex = Execution.from_record(record)
            self._track(ex)
            if ex.started_at and kernel.current is None:
                ex.note(
                    "The MCP server restarted while this was running; a little output from that moment may be missing."
                )
                ex.acked = True
                kernel.current = ex
                log.info("resuming execution %s", ex.id)
            else:
                ex.note(
                    "Never started: the MCP server restarted first. Re-run it if still needed."
                )
                ex.status, ex.finished_at = (
                    "cancelled",
                    dt.datetime.now(dt.timezone.utc),
                )
                ex.done.set()
                self.journal.save(ex.to_record())

    def _on_disconnect(self) -> None:
        if self._reconnect_task is None or self._reconnect_task.done():
            self._reconnect_task = asyncio.create_task(
                self._reconnect(), name="colab-reconnect"
            )

    async def _reconnect(self) -> None:
        """The websocket dropped: get it back. Running code is unaffected meanwhile."""
        for delay in RECONNECT_DELAYS:
            await asyncio.sleep(delay)
            async with self._lock:
                if self.kernel is None or self.kernel.connected:
                    return
                try:
                    await self._connect_kernel()
                    self.phase = "ready"
                    return
                except ColabMCPError as e:
                    self.last_error = str(e)
                    log.warning("reconnect failed: %s", e)
                    if self.runtime is None:
                        return
        self.phase = "disconnected (the next call retries)"

    async def _forget_runtime(self) -> None:
        self.runtime = None
        self.kernel_id = None
        await self._disconnect(("lost", "Colab shut the runtime down."))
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
                async with self._lock:
                    await self._forget_runtime()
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
            name = (
                self.runtime.name if self.runtime else self._load_state().get("runtime")
            )
            if name:
                await self.api.delete_runtime(name)
            await self._disconnect(("lost", "The runtime was stopped."))
            self.runtime = None
            self.kernel_id = None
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
        async with self._lock:
            assert self.server and self.kernel_id and self.kernel
            # close first: the restart itself would otherwise look like a crash
            await self.kernel.close(("lost", "The kernel was restarted."))
            await self.server.restart(self.kernel_id)
            self.kernel = self._new_kernel(self.journal.session_id)
            await self.kernel.connect()
            self.kernel_note = None

    async def interrupt(self) -> list[Execution]:
        """Stop the running code and drop everything queued behind it."""
        await self.reattach()
        if not (self.server and self.kernel_id and self.kernel):
            raise ColabMCPError(
                Stage.KERNEL, "No kernel is running, nothing to interrupt."
            )
        dropped = list(self.kernel.queue)
        for ex in dropped:
            self.kernel.cancel_queued(ex, "Cancelled by interrupt_kernel.")
        await self.server.interrupt(self.kernel_id)
        return dropped

    async def cancel(self, execution_id: str) -> str:
        """Cancel one execution: 'finished' | 'cancelled' | 'interrupted'."""
        await self.reattach()
        ex, live = self.find_execution(execution_id)
        if ex is None:
            raise ColabMCPError(
                Stage.EXECUTION,
                f"Unknown execution_id '{execution_id}'.",
                fix="Call `list_executions` to see recent ones.",
            )
        if ex.done.is_set():
            return "finished"
        if not live or not self.kernel or not self.server or not self.kernel_id:
            raise ColabMCPError(
                Stage.EXECUTION,
                "That execution belongs to another running colab-mcp server (e.g. Claude Desktop vs Claude Code).",
                fix="Cancel it from there, or use `interrupt_kernel` to stop whatever the kernel is running.",
            )
        if self.kernel.cancel_queued(ex, "Cancelled before it started."):
            return "cancelled"
        if not ex.acked and self.kernel.kernel_state == "busy":
            raise ColabMCPError(
                Stage.EXECUTION,
                "That code is waiting inside the kernel behind code from elsewhere, so it can't be cancelled on its own.",
                fix="`interrupt_kernel` stops what is running now.",
            )
        await self.server.interrupt(self.kernel_id)
        return "interrupted"

    async def submit(self, *executions: Execution) -> None:
        kernel = await self.ensure_ready()
        for ex in executions:
            self._track(ex)
            kernel.submit(ex)

    def env_changed(self) -> None:
        if self.kernel:
            self.kernel.prelude = ENV_PRELUDE

    async def shutdown(self) -> None:
        if self.settings.stop_on_exit and self.runtime:
            try:
                await self.stop()
                return
            except ColabMCPError as e:
                log.warning("couldn't stop runtime on exit: %s", e)
        # leave running code marked as running: the next server process resumes it
        await self._disconnect(None)
        if self._flush_handle:
            self._flush_handle.cancel()
        self._flush_journal()
        self.journal.release()

    async def describe(self) -> str:
        lines = [f"Runtime phase: {self.phase}"]
        if self.runtime:
            spec = self.runtime.spec.label() if self.runtime.spec else "unknown type"
            lines.append(f"Runtime: {self.runtime.name} ({spec}) - {self.origin}")
        else:
            lines.append(
                "Runtime: none (one is created automatically when you run code)"
            )
        if self.kernel and self.server and self.kernel_id:
            try:
                info = await self.server.kernel_info(self.kernel_id) or {}
            except ColabMCPError:
                info = {}
            state = info.get("execution_state") or self.kernel.kernel_state
            lines.append(
                f"Kernel: {state}, {'connected' if self.kernel.connected else 'reconnecting'}"
            )
            lines += self._describe_work(self.kernel, state, info.get("last_activity"))
            if self.kernel_note:
                lines.append(f"Note: {self.kernel_note}")
        if self.last_error:
            lines.append(f"Last error: {self.last_error}")
        return "\n".join(lines)

    def _describe_work(
        self, kernel: KernelConnection, state: str, last_activity: str | None
    ) -> list[str]:
        from colab_mcp.outputs import last_lines

        lines = []
        ex = kernel.current
        if ex and (ex.acked or state != "busy"):
            lines.append(
                f"Running: execution {ex.id} for {ex.elapsed:.0f}s: {ex.preview}"
            )
            tail = last_lines(ex.outputs, 5)
            if tail:
                lines += ["  latest output:", *(f"  | {row}" for row in tail)]
        elif state == "busy":
            lines.append(
                "Running: code that was not started by this server (another client?)"
            )
            if ex:
                lines.append(f"Waiting behind it: execution {ex.id}: {ex.preview}")
        for q in kernel.queue:
            lines.append(f"Queued: execution {q.id}: {q.preview}")
        if state == "idle" and last_activity:
            try:
                then = dt.datetime.fromisoformat(last_activity.replace("Z", "+00:00"))
            except ValueError:
                return lines
            idle = (dt.datetime.now(dt.timezone.utc) - then).total_seconds() / 60
            if idle >= 10:
                lines.append(
                    f"IDLE for {idle:.0f} min but still holding the machine. If no job is running, call `stop_runtime`."
                )
        return lines

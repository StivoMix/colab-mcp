"""The MCP server: tools for Colab runtimes, notebooks, code execution and files."""

import asyncio
import logging
import re
import uuid
from collections.abc import Callable, Coroutine
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

from fastmcp import FastMCP
from fastmcp.tools.tool import ToolResult
from fastmcp.utilities.types import Image
from mcp.types import TextContent
from pydantic import Field

from colab_mcp.api import ColabApi
from colab_mcp.auth import AuthManager, setup_steps
from colab_mcp.config import Settings
from colab_mcp.errors import ColabMCPError, Stage
from colab_mcp.kernel import Execution
from colab_mcp.notebook import Notebook
from colab_mcp.outputs import (
    error_summary,
    images_from_outputs,
    outputs_to_text,
    strip_ansi,
    truncate,
)
from colab_mcp.runtime import RuntimeManager

log = logging.getLogger(__name__)

INSTRUCTIONS = """\
Runs Python on Google Colab runtimes (free/Pro GPUs & TPUs) without a browser tab.

Typical flow:
  1. `status` - sign-in, runtime, what is running right now. Call it first, and whenever unsure.
  2. `start_runtime(accelerator="T4")` for a GPU. (A CPU runtime starts by itself when code runs.)
  3. `open_notebook(path, create=True)`, then `add_cell(source, run=True)` / `edit_cell` / `run_cells`.
     `execute_code` is for scratch code that shouldn't go in the notebook.

Which tool runs what:
  - training / downloads / anything over a minute: `run_background(command)` -> job_id, then
    `job_status(job_id)`. Jobs are separate processes: they survive kernel restarts and interrupts.
  - shell commands: `run_shell` (stdout, stderr, exit code). Works while the kernel is busy.
  - Python that needs the notebook's variables: `execute_code` / cells. One runs at a time;
    others queue. Variables live only in kernel memory.

No call blocks longer than about a minute, whatever `timeout` you pass. "STILL RUNNING" is not an
error: the code continues, so poll with `wait_for_execution` / `job_status`. Never re-run it.
If a call is lost or the server restarts, nothing is lost: `status` reattaches, and
`list_executions` / `list_jobs` show what ran and its output.
Call `stop_runtime` when finished: an idle runtime keeps using quota.
"""

T = TypeVar("T")
Content = str | Image
RunResult = list[Content]


def as_result(parts: RunResult) -> ToolResult:
    """Text + image blocks (a plain list of strings would be JSON-encoded into one blob)."""
    content = [
        TextContent(type="text", text=p) if isinstance(p, str) else p.to_image_content()
        for p in parts
    ]
    return ToolResult(content=content)


Accel = Annotated[
    str | None,
    Field(
        description="Runtime type: 'NONE' (CPU), 'T4', 'L4', 'A100', 'H100', 'V5E-1', 'V6E-1', ... "
        "See `list_runtime_types`. Omit to use the default (CPU unless configured)."
    ),
]
CellArg = Annotated[
    int | str,
    Field(
        description="Cell index (0-based, negative counts from the end) or cell id from `list_cells`."
    ),
]
Timeout = Annotated[
    float,
    Field(
        description="Seconds to wait for the result. Capped at about 50 (larger values are accepted but "
        "don't wait longer); after that you get the partial output and an id to poll. Nothing is stopped.",
        ge=0,
    ),
]
Lines = Annotated[
    int, Field(description="How many of the last log lines to return.", ge=1, le=2000)
]
Cwd = Annotated[str, Field(description="Working directory on the runtime.")]


class App:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.auth = AuthManager(settings)
        self.api = ColabApi(settings, self.auth)
        self.runtime = RuntimeManager(settings, self.auth, self.api)
        self.notebook: Notebook | None = None
        self.log_file: Path | None = None
        self.runtime.on_execution_done = self._save_cell_outputs
        self._calls: dict[str, asyncio.Task] = {}

    def nb(self) -> Notebook:
        if self.notebook is None:
            raise ColabMCPError(
                Stage.NOTEBOOK,
                "No notebook is open.",
                fix="Call `open_notebook` with a path (use create=True to start a new one).",
            )
        self.notebook.refresh()
        return self.notebook

    def resolve_path(self, path: str) -> Path:
        p = Path(path).expanduser()
        return p if p.is_absolute() else (self.settings.workdir / p)

    async def bounded(
        self, key: str, start: Callable[[], Coroutine[Any, Any, T]], what: str
    ) -> T:
        """Await a slow operation for at most max_wait.

        It keeps going in the background (a client giving up must not abort, say, the
        creation of a runtime), and repeating the call picks the same operation up again.
        """

        def finished(t: asyncio.Task) -> None:
            t.cancelled() or t.exception()  # mark errors as seen if nobody returns
            # an unclaimed result goes stale: a later call should really act again
            asyncio.get_running_loop().call_later(120, forget, t)

        def forget(t: asyncio.Task) -> None:
            if self._calls.get(key) is t:
                del self._calls[key]

        task = self._calls.get(key)
        if task is None:
            task = self._calls[key] = asyncio.create_task(start())
            task.add_done_callback(finished)
        await asyncio.wait({task}, timeout=self.settings.max_wait)
        if not task.done():
            raise ColabMCPError(
                Stage.RUNTIME,
                f"{what} is still in progress ({self.runtime.phase}).",
                fix="This is not a failure. Wait a few seconds and make the same call again to get the result.",
            )
        forget(task)
        return task.result()

    async def ready(
        self, accelerator: str | None = None, high_ram: bool | None = None
    ) -> None:
        if self.runtime.ready and accelerator is None and high_ram is None:
            return
        await self.bounded(
            f"start {accelerator} {high_ram}",
            lambda: self.runtime.ensure_ready(accelerator, high_ram),
            "Starting the runtime",
        )

    # ------------------------------------------------------------ execution

    def _save_cell_outputs(self, ex: Execution) -> None:
        """Write a finished execution back into its notebook cell."""
        if not ex.cell or ex.status in ("cancelled", "aborted"):
            return
        nb_path, cell_id = Path(ex.cell[0]), ex.cell[1]
        try:
            if self.notebook and self.notebook.path == nb_path:
                nb = self.notebook
                nb.refresh()
            else:
                nb = Notebook.open(nb_path)
            cell = next((c for c in nb.cells if c.get("id") == cell_id), None)
            if cell is None or cell.source != ex.code:
                ex.note(
                    "Outputs weren't saved to the notebook: the cell was edited or deleted meanwhile."
                )
            elif nb.set_outputs(cell_id, ex.outputs, ex.execution_count):
                nb.save()
        except ColabMCPError as e:
            ex.note(f"Couldn't save outputs into the notebook: {e}")

    async def wait(self, ex: Execution, timeout: float) -> None:
        try:
            await asyncio.wait_for(ex.done.wait(), min(timeout, self.settings.max_wait))
        except TimeoutError:
            pass

    async def run_code(
        self, code: str, timeout: float, cell: tuple[str, str] | None = None
    ) -> Execution:
        await self.ready()
        ex = Execution(code=code, cell=cell)
        await self.runtime.submit(ex)
        await self.wait(ex, timeout)
        return ex

    def _waiting_head(self, ex: Execution, label: str) -> str:
        kernel = self.runtime.kernel
        cur = kernel.current if kernel else None
        if ex.status == "queued":
            behind = (
                f"behind execution {cur.id} (running {cur.elapsed:.0f}s: {cur.preview})"
                if cur and cur is not ex
                else "until the kernel connection is back"
            )
            return (
                f"{label} is QUEUED, not started: waiting {behind}. execution_id={ex.id}. It will run by itself; "
                "`cancel_execution` removes it. To run something right now use `run_shell`."
            )
        if not ex.acked and kernel and kernel.kernel_state == "busy":
            return (
                f"{label} is QUEUED inside the kernel behind code this server didn't start. execution_id={ex.id}. "
                "`interrupt_kernel` stops what is running."
            )
        return (
            f"{label} is STILL RUNNING after {ex.elapsed:.0f}s, which is fine. execution_id={ex.id}. "
            "Poll with `wait_for_execution`, stop with `cancel_execution`. Don't run it again."
        )

    def render(self, ex: Execution, label: str) -> RunResult:
        if not ex.done.is_set():
            head = self._waiting_head(ex, label)
        elif ex.status == "ok":
            head = f"{label} finished OK in {ex.elapsed:.1f}s (execution_id={ex.id})."
        elif ex.status == "error":
            err = error_summary(ex.outputs) or "error"
            head = f"{label} FAILED after {ex.elapsed:.1f}s with {err}"
        elif ex.status == "cancelled":
            head = f"{label} was cancelled and did not run."
        elif ex.status == "unknown":
            head = f"{label} ended, but its final result was not received."
        elif ex.status == "lost":
            head = f"{label} was lost after {ex.elapsed:.1f}s."
        else:
            head = f"{label} ended with status '{ex.status}' after {ex.elapsed:.1f}s."
        text = outputs_to_text(ex.outputs)
        body = [head]
        if text:
            body.append("--- output ---\n" + text)
        elif ex.status == "ok":
            body.append("(no output)")
        for note in ex.notes:
            body.append(f"NOTE: {note}")
        result: RunResult = ["\n".join(body)]
        result.extend(images_from_outputs(ex.outputs))
        return result


def render_job(job: dict[str, Any], label: str = "Job") -> str:
    state = {
        "running": "is RUNNING",
        "exited": f"exited with code {job['exit_code']}",
        "stopped": "was stopped",
        "killed": "was KILLED without an exit code (usually out of memory)",
    }[job["status"]]
    lines = [f"{label} {job['job_id']} {state} ({job['elapsed']:.0f}s)."]
    for name in ("stdout", "stderr"):
        text = truncate(strip_ansi(job[name]))
        if text.strip():
            lines.append(f"--- {name} ---\n{text}")
    if not (job["stdout"].strip() or job["stderr"].strip()):
        lines.append("(no output yet)" if job["status"] == "running" else "(no output)")
    if job["truncated"]:
        lines.append(f"Only the end is shown. Full log on the runtime: {job['log']}")
    return "\n".join(lines)


def read_secret(path: Path, name: str) -> str | None:
    """NAME=value from secrets.env (blank lines, # comments and quotes allowed)."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return None
    for line in text.splitlines():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and key.strip() == name:
            return value.strip().strip("\"'")
    return None


def build_server(settings: Settings | None = None) -> tuple[FastMCP, App]:
    settings = settings or Settings()
    app = App(settings)

    @asynccontextmanager
    async def lifespan(_server):
        if settings.eager_start and app.auth.has_any_credentials():
            app.runtime.start_in_background()
        try:
            yield
        finally:
            await app.runtime.shutdown()
            await app.api.aclose()

    mcp = FastMCP(name="colab", instructions=INSTRUCTIONS, lifespan=lifespan)

    def _job_row(j: dict[str, Any]) -> str:
        code = f" code {j['exit_code']}" if j["exit_code"] is not None else ""
        last = strip_ansi(j["stdout"] or j["stderr"]).strip()[-150:]
        return (
            f"- {j['job_id']}: {j['status']}{code}, {j['elapsed']:.0f}s, {j['command'][:80]!r}"
            + (f"\n    | {last}" if last else "")
        )

    async def _other_runtimes() -> list[str]:
        """Warn about machines still held besides the current one."""
        try:
            rts = await app.api.list_runtimes()
        except ColabMCPError:
            return []
        cur = app.runtime.runtime.name if app.runtime.runtime else None
        return [
            f"WARNING: another runtime is also up and using quota: {r.name} "
            f"({r.spec.label() if r.spec else '?'}). `attach_runtime` to use it, or `stop_runtime` with its id."
            for r in rts
            if r.name != cur
        ]

    # ============================================================ status & auth

    @mcp.tool
    async def status() -> str:
        """What is going on right now: sign-in, runtime, kernel (idle/busy), running and queued code with its
        latest output, jobs, notebook. Reattaches to the previous runtime if the server was restarted.
        Never starts a runtime. Call it first, and whenever something is unclear."""
        lines = ["== Auth =="]
        try:
            lines.append("Signed in as " + await app.auth.describe_account())
        except ColabMCPError as e:
            lines.append(str(e))
        lines.append(
            f"OAuth client file: {settings.client_secrets_path} "
            f"({'found' if settings.client_secrets_path.exists() else 'MISSING'})"
        )
        lines += ["", "== Runtime =="]
        try:
            await app.bounded("reattach", app.runtime.reattach, "Reattaching")
        except ColabMCPError as e:
            lines.append(str(e))
        lines.append(await app.runtime.describe())
        lines += await _other_runtimes()
        if app.runtime.ready:
            lines += ["", "== Background jobs =="]
            try:
                async with asyncio.timeout(20):
                    jobs = await app.runtime.ops.call("list_jobs")
                running = [j for j in jobs if j["status"] == "running"]
                lines += [_job_row(j) for j in running] or [
                    f"none running ({len(jobs)} finished, see `list_jobs`)"
                ]
            except (ColabMCPError, TimeoutError) as e:
                lines.append(f"couldn't check: {e or 'timed out'}")
        lines += ["", "== Notebook =="]
        lines.append(
            str(app.notebook.path)
            if app.notebook
            else "none open (call `open_notebook`)"
        )
        lines += [
            "",
            "== Config ==",
            f"Home: {settings.home}",
            f"Default runtime: {settings.default_accelerator}"
            f"{' High-RAM' if settings.default_high_ram else ''}",
            f"Relative notebook paths resolve against: {settings.workdir}",
            f"Log file: {app.log_file or 'stderr only'}",
        ]
        return "\n".join(lines)

    @mcp.tool
    async def login() -> str:
        """Sign in to Google (opens a browser tab; waits until you finish). Needed once - the login is cached."""
        who = await app.bounded(
            "login", app.auth.login, "Sign-in (finish it in the browser tab)"
        )
        return f"Signed in as {who}."

    @mcp.tool
    async def logout() -> str:
        """Forget the cached Google login (use if you want to switch accounts or re-grant permissions)."""
        removed = app.auth.logout()
        return "Logged out." if removed else "No cached login to remove."

    @mcp.tool
    async def setup_help() -> str:
        """Step-by-step instructions for the one-time Google Cloud setup this server needs."""
        return setup_steps(settings)

    # ================================================================ runtime

    @mcp.tool
    async def list_runtime_types() -> str:
        """List the Colab machine types (CPU/GPU/TPU, standard/High-RAM) and whether your account can use them."""
        specs = await app.api.list_runtime_specs()
        if not specs:
            return "Colab returned no runtime types."
        rows = [
            f"- {s.label():<22} accelerator='{s.accelerator}' high_ram={s.high_ram} "
            f"{'' if s.eligible else '(NOT available to your account)'}"
            for s in specs
        ]
        return "Runtime types:\n" + "\n".join(rows)

    @mcp.tool
    async def start_runtime(
        accelerator: Accel = None, high_ram: bool | None = None
    ) -> str:
        """Make sure a runtime is up. Reuses the current one if it's still alive and never starts a second one
        beside it; the result says whether it was created or reattached. If a different type is
        running you get an error instead (see `change_runtime_type`)."""
        before = app.runtime.runtime.name if app.runtime.runtime else None
        await app.ready(accelerator, high_ram)
        _save_runtime_type()
        rt = app.runtime.runtime
        if before and rt and rt.name == before:
            head = "Already running; nothing new was started."
        else:
            head = f"Runtime ready: {app.runtime.origin}."
            if app.runtime.origin.startswith("created"):
                head += await _cost_note()
        return "\n".join([head, await app.runtime.describe(), *await _other_runtimes()])

    async def _cost_note() -> str:
        # Google's API for live compute-unit numbers is private, so only the tier is known
        try:
            tier = (await app.api.get_subscription()).get("tier", "")
        except ColabMCPError:
            return ""
        if tier.endswith("FREE"):
            return "\nFree tier: no charge, but GPU time is limited. Stop it when done."
        return (
            "\nThis uses compute units for as long as it is up, even idle. "
            "Rates: https://colab.research.google.com/signup"
        )

    def _save_runtime_type() -> None:
        rt = app.runtime.runtime
        if app.notebook and rt and rt.spec:
            app.notebook.refresh()
            app.notebook.set_colab_runtime_metadata(
                rt.spec.accelerator, rt.spec.high_ram
            )
            app.notebook.save()

    @mcp.tool
    async def attach_runtime(
        runtime_id: Annotated[str, Field(description="An id from `list_runtimes`.")],
    ) -> str:
        """Use one specific runtime that already exists (from `list_runtimes`). Never creates one, and leaves
        the previously used one running."""
        await app.bounded(
            f"attach {runtime_id}",
            lambda: app.runtime.attach(runtime_id),
            "Attaching",
        )
        _save_runtime_type()
        return "Attached.\n" + await app.runtime.describe()

    @mcp.tool
    async def change_runtime_type(
        accelerator: Annotated[
            str,
            Field(description="'NONE' for CPU, or e.g. 'T4', 'L4', 'A100', 'V5E-1'."),
        ],
        high_ram: bool = False,
    ) -> str:
        """Switch to a different machine type (like Runtime > Change runtime type in Colab).
        This replaces the VM: all Python variables and files in /content are lost."""
        spec = await app.bounded(
            f"change {accelerator} {high_ram}",
            lambda: app.runtime.change_type(accelerator, high_ram),
            "Changing the runtime type",
        )
        _save_runtime_type()
        return (
            f"Now running on {spec.label()}. Variables, files, jobs and `set_env` values were reset.\n"
            + await app.runtime.describe()
        )

    @mcp.tool
    async def stop_runtime(
        runtime_id: Annotated[
            str | None,
            Field(
                description="A runtime from `list_runtimes`. Omit for the current one."
            ),
        ] = None,
    ) -> str:
        """Shut down a runtime and release the machine (stops quota / compute-unit use). Its files, variables and
        jobs are deleted, so `download_file` anything you need first."""
        current = app.runtime.runtime.name if app.runtime.runtime else None
        if runtime_id and runtime_id.split("/")[-1] != (current or "").split("/")[-1]:
            await app.api.delete_runtime(runtime_id)
            return f"Stopped {runtime_id}."
        name = await app.runtime.stop()
        return f"Stopped {name}." if name else "No runtime was running."

    @mcp.tool
    async def list_runtimes() -> str:
        """List all your active Colab runtimes created through the API (useful when you hit the runtime limit)."""
        rts = await app.api.list_runtimes()
        if not rts:
            return "No active runtimes."
        cur = app.runtime.runtime.name if app.runtime.runtime else None
        return "\n".join(
            f"- {r.name} ({r.spec.label() if r.spec else '?'}){'  <- current' if r.name == cur else ''}"
            for r in rts
        )

    @mcp.tool
    async def runtime_info() -> str:
        """Hardware of the current runtime (GPU, RAM, disk) plus your Colab
        subscription tier. Works while code is running."""
        await app.ready()
        parts = [
            await app.runtime.describe(),
            await app.runtime.ops.call("hardware"),
        ]
        try:
            tier = (await app.api.get_subscription()).get("tier", "?")
            parts.append(f"Subscription: {tier.removeprefix('SUBSCRIPTION_TIER_')}")
        except ColabMCPError as e:
            parts.append(f"Subscription: unavailable ({e.message})")
        return "\n".join(parts)

    @mcp.tool
    async def restart_kernel() -> str:
        """Restart Python: clears all variables and stops running cells, but keeps files, packages and
        background jobs."""
        await app.ready()
        await app.bounded(
            "restart", app.runtime.restart_kernel, "Restarting the kernel"
        )
        return "Kernel restarted. All variables are gone; files, installed packages and background jobs remain."

    @mcp.tool
    async def interrupt_kernel() -> str:
        """Stop whatever the kernel is running AND drop everything queued behind it. To stop just one thing
        use `cancel_execution`. Background jobs are not affected (`stop_job`)."""
        dropped = await app.runtime.interrupt()
        return "Interrupt sent." + (
            f" Also dropped {len(dropped)} queued execution(s)." if dropped else ""
        )

    @mcp.tool
    async def set_env(
        name: Annotated[str, Field(description="Variable name, e.g. HF_TOKEN.")],
        value: Annotated[
            str | None,
            Field(
                description="Omit for secrets: it is then read from the user's local secrets file, so it never "
                "appears in the chat. Pass it only for non-secret settings."
            ),
        ] = None,
        remove: bool = False,
    ) -> str:
        """Set an environment variable (like HF_TOKEN) for cells, shell commands and background jobs started
        from now on. Lasts as long as the runtime, including across kernel restarts."""
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ColabMCPError(Stage.CONFIG, f"'{name}' is not a valid variable name.")
        if remove:
            value = None
        elif value is None:
            value = read_secret(settings.secrets_path, name)
            if value is None:
                raise ColabMCPError(
                    Stage.CONFIG,
                    f"{name} is not in {settings.secrets_path}.",
                    fix=f"Ask the user to add a line `{name}=...` to that file themselves, then call this again. "
                    "Don't ask them to paste a secret into the chat.",
                )
        await app.ready()
        names = await app.runtime.ops.call("set_env", values={name: value})
        app.runtime.env_changed()
        what = (
            f"Removed {name} (a running kernel keeps it until `restart_kernel`)"
            if remove
            else f"Set {name}"
        )
        return f"{what}. Now set on this runtime: {', '.join(names) or 'nothing'}."

    # =============================================================== execution

    @mcp.tool
    async def execute_code(code: str, timeout: Timeout = 50) -> ToolResult:
        """Run Python in the notebook's kernel WITHOUT adding a cell (scratch work, inspecting variables).
        Magics and !commands work; plots come back as images. If the kernel is busy this queues.
        For long work use `run_background`, for shell commands `run_shell`."""
        ex = await app.run_code(code, timeout)
        return as_result(app.render(ex, "Scratch code (not saved to the notebook)"))

    @mcp.tool
    async def wait_for_execution(
        execution_id: str, timeout: Timeout = 50
    ) -> ToolResult:
        """Output so far (or the final result) of any recent execution, by id. Also works for calls whose reply
        was lost and after a server restart. Use timeout=0 to just look."""
        ex, live = app.runtime.find_execution(execution_id)
        if ex and not live and not ex.done.is_set():
            # probably started by the server process before this one: reattaching resumes it
            await app.bounded("reattach", app.runtime.reattach, "Reattaching")
            ex, live = app.runtime.find_execution(execution_id)
        if ex is None:
            raise ColabMCPError(
                Stage.EXECUTION,
                f"Unknown execution_id '{execution_id}'.",
                fix="Call `list_executions` (the last 50 are kept). For a job_id use `job_status`.",
            )
        if live:
            await app.wait(ex, timeout)
        elif not ex.done.is_set():
            return as_result(
                [
                    f"Execution {execution_id} is not connected to this server: either another colab-mcp process "
                    "is running it, or its runtime is gone. Output when last saved:\n"
                    + (outputs_to_text(ex.outputs) or "(none)")
                ]
            )
        return as_result(app.render(ex, f"Execution {execution_id}"))

    @mcp.tool
    async def list_executions(
        limit: Annotated[int, Field(ge=1, le=50)] = 10,
    ) -> str:
        """Recent executions, newest first, with ids and status. Use it when a reply was lost, to find out
        whether the code ran, then `wait_for_execution` for the output."""
        rows = []
        for record in app.runtime.journal.recent()[:limit]:
            ex, _ = app.runtime.find_execution(record["id"])
            if ex:
                rows.append(
                    f"- {ex.id}: {ex.status}, {ex.elapsed:.0f}s, "
                    f"{ex.created_at.astimezone():%Y-%m-%d %H:%M:%S}, "
                    f"{'cell' if ex.cell else 'scratch'}: {ex.preview}"
                )
        return "\n".join(rows) or "Nothing has been run yet."

    @mcp.tool
    async def cancel_execution(execution_id: str) -> str:
        """Cancel one execution: removes it if it's still queued, interrupts it if it's running. Others are kept."""
        return {
            "finished": "It had already finished; nothing to cancel.",
            "cancelled": "Cancelled before it started. Whatever else is running continues.",
            "interrupted": "Interrupt sent. Anything queued behind it now runs.",
        }[await app.runtime.cancel(execution_id)]

    # ============================================================ shell & jobs

    async def _start_job(
        command: str, cwd: str, name: str | None, split_stderr: bool
    ) -> str:
        await app.ready()
        slug = re.sub(r"[^A-Za-z0-9]+", "-", name or "").strip("-")[:30]
        job_id = f"{slug or 'job'}-{uuid.uuid4().hex[:6]}"
        await app.runtime.ops.call(
            "start_job",
            job_id=job_id,
            command=command,
            cwd=cwd,
            name=name,
            split_stderr=split_stderr,
        )
        return job_id

    @mcp.tool
    async def run_shell(
        command: Annotated[
            str, Field(description="A bash command; pipes and multiple lines work.")
        ],
        timeout: Timeout = 50,
        cwd: Cwd = "/content",
    ) -> str:
        """Run a shell command on the runtime; returns stdout, stderr and exit code. Works while the kernel is
        busy. If it outlasts the timeout it carries on as a background job and you get its job_id.
        Each call is a new shell (cd and exports don't carry over)."""
        job_id = await _start_job(command, cwd, "shell", True)
        job = await app.runtime.ops.wait_job(
            job_id, min(timeout, settings.max_wait), lines=1000
        )
        text = render_job(job, "Command")
        if job["status"] == "running":
            text += "\nIt continues as a background job: poll with `job_status`, don't run it again."
        return text

    @mcp.tool
    async def run_background(
        command: Annotated[
            str, Field(description="A bash command, e.g. 'python train.py --epochs 3'.")
        ],
        name: Annotated[
            str | None, Field(description="Short label, used in the job_id.")
        ] = None,
        cwd: Cwd = "/content",
    ) -> str:
        """Start a long command (training, downloads) as a detached job and return its job_id right away.
        It is independent of the kernel: cells still run meanwhile, and it survives kernel restarts and
        this server restarting. It can't see notebook variables. Output goes to a log, see `job_status`."""
        job_id = await _start_job(command, cwd, name, False)
        # a short look, to catch commands that fail immediately
        return render_job(await app.runtime.ops.wait_job(job_id, 2, lines=20))

    @mcp.tool
    async def job_status(
        job_id: str,
        lines: Lines = 30,
        wait: Annotated[
            float,
            Field(
                description="Wait up to this many seconds for it to finish (max about 50).",
                ge=0,
            ),
        ] = 0,
    ) -> str:
        """Status (running / exit code), run time and the last log lines of a background job."""
        await app.ready()
        return render_job(
            await app.runtime.ops.wait_job(job_id, min(wait, settings.max_wait), lines)
        )

    @mcp.tool
    async def list_jobs() -> str:
        """All background jobs and shell commands on the current runtime, each with its last log line."""
        await app.ready()
        jobs = await app.runtime.ops.call("list_jobs")
        return "\n".join(_job_row(j) for j in jobs) or "No jobs on this runtime."

    @mcp.tool
    async def stop_job(job_id: str) -> str:
        """Stop a background job and all its child processes. The log is kept."""
        await app.ready()
        job = await app.runtime.ops.call("stop_job", job_id=job_id)
        if job is None:
            raise ColabMCPError(
                Stage.EXECUTION, f"No job '{job_id}'.", fix="Call `list_jobs`."
            )
        return render_job(job)

    # ================================================================ notebook

    @mcp.tool
    async def open_notebook(
        path: Annotated[
            str,
            Field(
                description="Path to a .ipynb file. Relative paths resolve against the work dir."
            ),
        ],
        create: Annotated[
            bool, Field(description="Create an empty notebook if it doesn't exist.")
        ] = False,
    ) -> str:
        """Open (or create) a local .ipynb notebook to edit and run. Its cells run on the Colab runtime and
        outputs are saved back into the file."""
        nb = Notebook.open(app.resolve_path(path), create=create)
        app.notebook = nb
        return nb.summary()

    @mcp.tool
    async def list_cells(
        include_source: bool = True,
        max_lines: Annotated[
            int, Field(description="Source lines shown per cell.", ge=1)
        ] = 6,
    ) -> str:
        """Show the open notebook's cells: index, id, type, whether it ran / errored, and the start of the source."""
        return app.nb().summary(include_source, max_lines)

    @mcp.tool
    async def get_cell(cell: CellArg) -> ToolResult:
        """Full source and saved outputs of one cell (images included)."""
        nb = app.nb()
        idx = nb.index_of(cell)
        out: RunResult = [nb.cell_text(idx)]
        out.extend(images_from_outputs(nb.cells[idx].get("outputs") or []))
        return as_result(out)

    def _code_cell(idx: int) -> tuple[str, tuple[str, str]]:
        nb = app.nb()
        c = nb.cells[idx]
        if c.cell_type != "code":
            raise ColabMCPError(
                Stage.NOTEBOOK,
                f"Cell {idx} is a {c.cell_type} cell, not code - nothing to run.",
            )
        return c.source, (str(nb.path), c["id"])

    async def _run_cell_idx(idx: int, timeout: float) -> RunResult:
        source, cell = _code_cell(idx)
        return app.render(await app.run_code(source, timeout, cell), f"Cell [{idx}]")

    @mcp.tool
    async def add_cell(
        source: str,
        cell_type: Literal["code", "markdown", "raw"] = "code",
        position: Annotated[
            int | None,
            Field(description="Insert at this index; omit to append at the end."),
        ] = None,
        run: Annotated[
            bool, Field(description="Run the cell right away (code cells only).")
        ] = False,
        timeout: Timeout = 50,
    ) -> ToolResult:
        """Add a cell to the open notebook (optionally running it)."""
        nb = app.nb()
        idx = nb.add(source, cell_type, position)
        nb.save()
        msg = f"Added {cell_type} cell at index {idx} (id={nb.cells[idx]['id']})."
        if run and cell_type == "code":
            res = await _run_cell_idx(idx, timeout)
            res[0] = f"{msg}\n{res[0]}"
            return as_result(res)
        return as_result([msg])

    @mcp.tool
    async def edit_cell(
        cell: CellArg,
        source: Annotated[
            str | None, Field(description="New full source. Omit to keep it.")
        ] = None,
        cell_type: Annotated[
            Literal["code", "markdown", "raw"] | None,
            Field(description="Convert cell type."),
        ] = None,
        run: bool = False,
        timeout: Timeout = 50,
    ) -> ToolResult:
        """Replace a cell's source and/or change its type (optionally re-running it)."""
        nb = app.nb()
        idx = nb.edit(cell, source, cell_type)
        nb.save()
        msg = f"Updated cell [{idx}] (id={nb.cells[idx]['id']})."
        if run and nb.cells[idx].cell_type == "code":
            res = await _run_cell_idx(idx, timeout)
            res[0] = f"{msg}\n{res[0]}"
            return as_result(res)
        return as_result([msg])

    @mcp.tool
    async def replace_in_cell(
        cell: CellArg,
        old_text: Annotated[
            str,
            Field(
                description="Exact text to find; must occur exactly once in the cell."
            ),
        ],
        new_text: str,
    ) -> str:
        """Small targeted edit inside a cell (find & replace) without resending the whole source."""
        nb = app.nb()
        idx = nb.replace_in_cell(cell, old_text, new_text)
        nb.save()
        return f"Edited cell [{idx}]."

    @mcp.tool
    async def delete_cell(cell: CellArg) -> str:
        """Delete a cell from the open notebook."""
        nb = app.nb()
        removed = nb.delete(cell)
        nb.save()
        preview = removed.source.splitlines()[0][:60] if removed.source else ""
        return f"Deleted {removed.cell_type} cell id={removed.get('id')} ('{preview}'). {len(nb.cells)} cells remain."

    @mcp.tool
    async def move_cell(
        cell: CellArg, to: Annotated[int, Field(description="Destination index.")]
    ) -> str:
        """Move a cell to a new position."""
        nb = app.nb()
        new_idx = nb.move(cell, to)
        nb.save()
        return f"Moved cell to index {new_idx}."

    @mcp.tool
    async def run_cell(cell: CellArg, timeout: Timeout = 50) -> ToolResult:
        """Run one code cell on the Colab runtime; outputs are returned and saved into the notebook."""
        nb = app.nb()
        idx = nb.index_of(cell)
        return as_result(await _run_cell_idx(idx, timeout))

    @mcp.tool
    async def run_cells(
        start: Annotated[int, Field(description="First cell index (inclusive).")] = 0,
        end: Annotated[
            int | None,
            Field(description="Last cell index (inclusive). Omit to run to the end."),
        ] = None,
        stop_on_error: bool = True,
        timeout: Timeout = 50,
    ) -> ToolResult:
        """Run a range of code cells in order ('Run all' when called with no arguments). If they aren't all done
        within the timeout, the rest keep running in order and save their outputs to the notebook."""
        nb = app.nb()
        n = len(nb.cells)
        if n == 0:
            return as_result(["The notebook has no cells."])
        first = nb.index_of(start)
        last = nb.index_of(end) if end is not None else n - 1
        await app.ready()
        group = uuid.uuid4().hex if stop_on_error else None
        runs: list[tuple[int, Execution]] = []
        for idx in range(first, last + 1):
            if app.nb().cells[idx].cell_type == "code":
                source, cell = _code_cell(idx)
                runs.append((idx, Execution(code=source, cell=cell, group=group)))
        if not runs:
            return as_result(["No code cells in that range."])
        await app.runtime.submit(*(ex for _, ex in runs))
        await app.wait(runs[-1][1], timeout)

        report: list[str] = []
        images: list[Image] = []
        waiting: list[str] = []
        for idx, ex in runs:
            if ex.status == "queued":
                waiting.append(f"[{idx}] execution_id={ex.id}")
                continue
            text, *rest = app.render(ex, f"Cell [{idx}]")
            report.append(str(text))
            images.extend(i for i in rest if isinstance(i, Image))
        if waiting:
            report.append(
                "Still queued; these run by themselves in order (don't run them again): "
                + ", ".join(waiting)
            )
        return as_result(["\n\n".join(report), *images[:4]])

    @mcp.tool
    async def clear_outputs(
        cell: Annotated[
            int | str | None, Field(description="Omit to clear every cell.")
        ] = None,
    ) -> str:
        """Clear outputs of one cell or the whole notebook."""
        nb = app.nb()
        nb.clear_outputs(cell)
        nb.save()
        return "Outputs cleared."

    # =================================================================== files

    def _display(api_rel: str) -> str:
        root = app.runtime.server._root if app.runtime.server else "/"
        return ("/" if root == "/" else "/content/") + api_rel.lstrip("/")

    @mcp.tool
    async def list_runtime_files(
        path: Annotated[
            str,
            Field(
                description="Folder on the runtime; relative paths are under /content."
            ),
        ] = "/content",
    ) -> str:
        """List files on the Colab runtime."""
        await app.ready()
        server = app.runtime.server
        assert server
        entries = await server.list_dir(await server.api_path(path))
        if not entries:
            return f"{path} is empty."
        rows = []
        for e in sorted(
            entries, key=lambda e: (e.get("type") != "directory", e.get("name", ""))
        ):
            size = e.get("size")
            kind = "dir " if e.get("type") == "directory" else "file"
            rows.append(
                f"{kind} {_display(e.get('path', e.get('name', '')))}"
                + (f"  ({size:,} bytes)" if isinstance(size, int) else "")
            )
        return "\n".join(rows)

    @mcp.tool
    async def upload_file(
        local_path: Annotated[str, Field(description="File on this computer.")],
        remote_path: Annotated[
            str | None,
            Field(description="Destination on the runtime (default /content/<name>)."),
        ] = None,
    ) -> str:
        """Upload a local file to the Colab runtime."""
        src = app.resolve_path(local_path)
        if not src.is_file():
            raise ColabMCPError(
                Stage.FILES,
                f"Local file '{src}' not found.",
                fix="Check the path (use an absolute path).",
            )
        await app.ready()
        server = app.runtime.server
        assert server
        dest = remote_path or f"/content/{src.name}"
        api_path = await server.api_path(dest)
        await app.bounded(
            f"upload {src} {dest}",
            lambda: server.upload(api_path, src.read_bytes()),
            "The upload",
        )
        return f"Uploaded {src} -> {dest} ({src.stat().st_size:,} bytes)."

    @mcp.tool
    async def download_file(
        remote_path: Annotated[
            str,
            Field(
                description="File on the runtime; relative paths are under /content."
            ),
        ],
        local_path: Annotated[
            str | None,
            Field(description="Where to save it (default: work dir / file name)."),
        ] = None,
    ) -> str:
        """Download a file from the Colab runtime to this computer (e.g. trained weights, results)."""
        await app.ready()
        server = app.runtime.server
        assert server
        api_path = await server.api_path(remote_path)
        data = await app.bounded(
            f"download {remote_path}", lambda: server.download(api_path), "The download"
        )
        dest = app.resolve_path(local_path or Path(remote_path).name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return f"Downloaded {remote_path} -> {dest} ({len(data):,} bytes)."

    @mcp.tool
    async def delete_runtime_file(remote_path: str) -> str:
        """Delete a file (or empty folder) on the Colab runtime."""
        await app.ready()
        server = app.runtime.server
        assert server
        await server.delete_file(await server.api_path(remote_path))
        return f"Deleted {remote_path}."

    return mcp, app

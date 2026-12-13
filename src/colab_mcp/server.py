"""The MCP server: tools for Colab runtimes, notebooks, code execution and files."""

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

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
from colab_mcp.outputs import error_summary, images_from_outputs, outputs_to_text
from colab_mcp.runtime import RuntimeManager

log = logging.getLogger(__name__)

INSTRUCTIONS = """\
Runs Python on Google Colab runtimes (free/Pro GPUs & TPUs) without a browser tab.

Typical flow:
  1. `status` - see whether you're signed in and what's running (call this first if anything fails).
  2. `open_notebook(path, create=True)` - work in a local .ipynb (open it in VS Code/Jupyter/Colab any time).
  3. `add_cell(source, run=True)` / `edit_cell` / `run_cell` / `run_cells` - edit and run cells.
     A CPU runtime starts automatically the first time code runs. For a GPU call
     `start_runtime(accelerator="T4")` (see `list_runtime_types`) or `change_runtime_type`.
  4. `execute_code` for scratch code that shouldn't go in the notebook.

Long jobs: run tools return after `timeout` seconds with partial output and an execution_id;
the code keeps running - poll with `wait_for_execution`, stop with `interrupt_kernel`.
Every error says which stage failed ([auth], [runtime], [kernel], ...) and how to fix it - relay the
fix to the user when it needs them (e.g. signing in).
"""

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
        description="Seconds to wait before returning partial output. The code keeps running after that.",
        ge=1,
        le=3600,
    ),
]


class App:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.auth = AuthManager(settings)
        self.api = ColabApi(settings, self.auth)
        self.runtime = RuntimeManager(settings, self.auth, self.api)
        self.notebook: Notebook | None = None
        self.log_file: Path | None = None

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

    # ------------------------------------------------------------ execution

    def _writeback(self, nb_path: Path, cell_id: str):
        def cb(ex: Execution) -> None:
            try:
                nb = (
                    self.notebook
                    if self.notebook and self.notebook.path == nb_path
                    else Notebook.open(nb_path)
                )
                nb.refresh()
                if nb.set_outputs(cell_id, ex.outputs, ex.execution_count):
                    nb.save()
            except ColabMCPError as e:
                ex.notes.append(f"Couldn't save outputs into the notebook: {e}")

        return cb

    async def run_code(
        self, code: str, timeout: float, cell: tuple[Path, str] | None = None
    ) -> tuple[Execution, bool]:
        ex = await self.runtime.execute(code)
        if cell:
            ex.on_done.append(self._writeback(*cell))
        try:
            await asyncio.wait_for(asyncio.shield(ex.done.wait()), timeout=timeout)
            return ex, True
        except TimeoutError:
            return ex, False

    @staticmethod
    def render(ex: Execution, finished: bool, label: str) -> RunResult:
        if not finished:
            head = (
                f"{label} is STILL RUNNING after {ex.elapsed:.0f}s (execution_id={ex.id}). It keeps running on Colab; "
                "call `wait_for_execution` to get more output, or `interrupt_kernel` to stop it."
            )
        elif ex.status == "ok":
            head = f"{label} finished OK in {ex.elapsed:.1f}s (execution_count={ex.execution_count})."
        elif ex.status == "error":
            err = error_summary(ex.outputs) or "error"
            head = f"{label} FAILED after {ex.elapsed:.1f}s with {err}"
        elif ex.status == "lost":
            head = f"{label}: lost contact with the kernel after {ex.elapsed:.1f}s."
        else:
            head = f"{label} ended with status '{ex.status}' after {ex.elapsed:.1f}s."
        text = outputs_to_text(ex.outputs)
        body = [head]
        if text:
            body.append("--- output ---\n" + text)
        elif finished and ex.status == "ok":
            body.append("(no output)")
        for note in ex.notes:
            body.append(f"NOTE: {note}")
        result: RunResult = ["\n".join(body)]
        result.extend(images_from_outputs(ex.outputs))
        return result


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

    # ============================================================ status & auth

    @mcp.tool
    async def status() -> str:
        """Health check: sign-in state, runtime/kernel state, open notebook, config & log locations.
        Call this first when something doesn't work - it pinpoints which piece is broken."""
        lines = ["== Auth =="]
        try:
            lines.append("Signed in as " + await app.auth.describe_account())
        except ColabMCPError as e:
            lines.append(str(e))
        lines.append(
            f"OAuth client file: {settings.client_secrets_path} "
            f"({'found' if settings.client_secrets_path.exists() else 'MISSING'})"
        )
        lines += ["", "== Runtime ==", app.runtime.describe()]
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
        who = await app.auth.login(open_browser=True)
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
        """Start (or reconnect to) a Colab runtime in the background and connect a Python kernel.
        Usually optional - running code auto-starts the default runtime. Creating one can take ~1-3 minutes."""
        await app.runtime.ensure_ready(accelerator=accelerator, high_ram=high_ram)
        if app.notebook and app.runtime.runtime and app.runtime.runtime.spec:
            s = app.runtime.runtime.spec
            app.notebook.refresh()
            app.notebook.set_colab_runtime_metadata(s.accelerator, s.high_ram)
            app.notebook.save()
        return "Runtime ready.\n" + app.runtime.describe()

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
        spec = await app.runtime.change_type(accelerator, high_ram)
        if app.notebook:
            app.notebook.refresh()
            app.notebook.set_colab_runtime_metadata(spec.accelerator, spec.high_ram)
            app.notebook.save()
        return (
            f"Now running on {spec.label()}. Variables were reset - re-run setup cells.\n"
            + app.runtime.describe()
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
        """Shut down a runtime and release the machine (stops compute-unit usage)."""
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
        """Hardware of the current runtime (GPU, RAM, disk) plus your Colab subscription / compute units."""
        await app.runtime.ensure_ready()
        parts = [app.runtime.describe()]
        ex, done = await app.run_code(
            "import shutil, os, subprocess\n"
            "t, u, f = shutil.disk_usage('/content')\n"
            "print(f'Disk: {u/1e9:.1f} / {t/1e9:.1f} GB used')\n"
            "try:\n"
            "    import psutil; m = psutil.virtual_memory(); print(f'RAM: {m.used/1e9:.1f} / {m.total/1e9:.1f} GB used')\n"
            "except Exception: pass\n"
            "r = subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu',"
            "'--format=csv,noheader'], capture_output=True, text=True) if shutil.which('nvidia-smi') else None\n"
            "print('GPU: ' + (r.stdout.strip() if r and r.returncode == 0 else 'none'))\n"
            "print('TPU: ' + ('yes' if os.environ.get('TPU_NAME') or os.path.exists('/dev/accel0') else 'none'))\n",
            timeout=60,
        )
        parts.append(
            outputs_to_text(ex.outputs) if done else "(hardware probe timed out)"
        )
        for name, fn in (
            ("Subscription", app.api.get_subscription),
            ("Usage", app.api.get_usage_info),
        ):
            try:
                info = await fn()
                parts.append(f"{name}: {info}")
            except ColabMCPError as e:
                parts.append(f"{name}: unavailable ({e.message})")
        return "\n".join(parts)

    @mcp.tool
    async def restart_kernel() -> str:
        """Restart Python on the runtime (clears all variables, keeps files and installed packages)."""
        await app.runtime.restart_kernel()
        return "Kernel restarted. All variables are cleared."

    @mcp.tool
    async def interrupt_kernel() -> str:
        """Stop the currently running code (like the stop button / KeyboardInterrupt)."""
        await app.runtime.interrupt()
        return "Interrupt sent."

    # =============================================================== execution

    @mcp.tool
    async def execute_code(code: str, timeout: Timeout = 120) -> ToolResult:
        """Run Python on the runtime WITHOUT adding it to the notebook (scratch work, inspection, pip installs).
        Supports IPython magics and shell commands (!pip install x, %time ...). Plots come back as images."""
        ex, done = await app.run_code(code, timeout)
        return as_result(app.render(ex, done, "Code"))

    @mcp.tool
    async def wait_for_execution(
        execution_id: str, timeout: Timeout = 120
    ) -> ToolResult:
        """Wait for a still-running execution (from a run tool that timed out) and return its output so far."""
        ex = app.runtime.executions.get(execution_id)
        if ex is None:
            raise ColabMCPError(
                Stage.EXECUTION,
                f"Unknown execution_id '{execution_id}'.",
                fix="It may be too old (only the last 50 are kept) or from before a server restart.",
            )
        try:
            await asyncio.wait_for(asyncio.shield(ex.done.wait()), timeout=timeout)
        except TimeoutError:
            pass
        return as_result(app.render(ex, ex.done.is_set(), f"Execution {execution_id}"))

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

    async def _run_cell_idx(idx: int, timeout: float) -> tuple[Execution, bool]:
        nb = app.nb()
        c = nb.cells[idx]
        if c.cell_type != "code":
            raise ColabMCPError(
                Stage.NOTEBOOK,
                f"Cell {idx} is a {c.cell_type} cell, not code - nothing to run.",
            )
        return await app.run_code(c.source, timeout, cell=(nb.path, c["id"]))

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
        timeout: Timeout = 120,
    ) -> ToolResult:
        """Add a cell to the open notebook (optionally running it)."""
        nb = app.nb()
        idx = nb.add(source, cell_type, position)
        nb.save()
        msg = f"Added {cell_type} cell at index {idx} (id={nb.cells[idx]['id']})."
        if run and cell_type == "code":
            ex, done = await _run_cell_idx(idx, timeout)
            res = app.render(ex, done, f"Cell [{idx}]")
            res[0] = msg + "\n" + res[0]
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
        timeout: Timeout = 120,
    ) -> ToolResult:
        """Replace a cell's source and/or change its type (optionally re-running it)."""
        nb = app.nb()
        idx = nb.edit(cell, source, cell_type)
        nb.save()
        msg = f"Updated cell [{idx}] (id={nb.cells[idx]['id']})."
        if run and nb.cells[idx].cell_type == "code":
            ex, done = await _run_cell_idx(idx, timeout)
            res = app.render(ex, done, f"Cell [{idx}]")
            res[0] = msg + "\n" + res[0]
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
    async def run_cell(cell: CellArg, timeout: Timeout = 120) -> ToolResult:
        """Run one code cell on the Colab runtime; outputs are returned and saved into the notebook."""
        nb = app.nb()
        idx = nb.index_of(cell)
        ex, done = await _run_cell_idx(idx, timeout)
        return as_result(app.render(ex, done, f"Cell [{idx}]"))

    @mcp.tool
    async def run_cells(
        start: Annotated[int, Field(description="First cell index (inclusive).")] = 0,
        end: Annotated[
            int | None,
            Field(description="Last cell index (inclusive). Omit to run to the end."),
        ] = None,
        stop_on_error: bool = True,
        timeout_per_cell: Timeout = 300,
    ) -> ToolResult:
        """Run a range of code cells in order ('Run all' when called with no arguments)."""
        nb = app.nb()
        n = len(nb.cells)
        if n == 0:
            return as_result(["The notebook has no cells."])
        first = nb.index_of(start)
        last = nb.index_of(end) if end is not None else n - 1
        report: list[str] = []
        images: list[Image] = []
        for idx in range(first, last + 1):
            nb = app.nb()
            if idx >= len(nb.cells) or nb.cells[idx].cell_type != "code":
                continue
            ex, done = await _run_cell_idx(idx, timeout_per_cell)
            rendered = app.render(ex, done, f"Cell [{idx}]")
            report.append(rendered[0])  # type: ignore[arg-type]
            images.extend(r for r in rendered[1:] if isinstance(r, Image))
            if not done:
                report.append(
                    f"Stopped the run at cell [{idx}] because it's still running; "
                    f"cells {idx + 1}..{last} were not started."
                )
                break
            if ex.status != "ok" and stop_on_error:
                report.append(
                    f"Stopped at cell [{idx}] because it failed; cells {idx + 1}..{last} were not run."
                )
                break
        return ["\n\n".join(report) or "No code cells in that range.", *images[:4]]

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
        await app.runtime.ensure_ready()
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
        await app.runtime.ensure_ready()
        server = app.runtime.server
        assert server
        dest = remote_path or f"/content/{src.name}"
        await server.upload(await server.api_path(dest), src.read_bytes())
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
        await app.runtime.ensure_ready()
        server = app.runtime.server
        assert server
        data = await server.download(await server.api_path(remote_path))
        dest = app.resolve_path(local_path or Path(remote_path).name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return f"Downloaded {remote_path} -> {dest} ({len(data):,} bytes)."

    @mcp.tool
    async def delete_runtime_file(remote_path: str) -> str:
        """Delete a file (or empty folder) on the Colab runtime."""
        await app.runtime.ensure_ready()
        server = app.runtime.server
        assert server
        await server.delete_file(await server.api_path(remote_path))
        return f"Deleted {remote_path}."

    return mcp, app

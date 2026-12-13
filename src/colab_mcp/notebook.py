"""A .ipynb file on disk that the tools edit, and whose cells run on the Colab runtime.

Cells can be referenced by 0-based index (negative counts from the end) or by cell id.
The file is re-read whenever it changes on disk, so edits made in VS Code / Jupyter
between tool calls are never clobbered.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import nbformat
from nbformat import NotebookNode
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_raw_cell

from colab_mcp.errors import ColabMCPError, Stage
from colab_mcp.outputs import error_summary, strip_ansi

CELL_TYPES = ("code", "markdown", "raw")
CellRef = int | str


class Notebook:
    def __init__(self, path: Path, nb: NotebookNode):
        self.path = path
        self.nb = nb
        self._mtime = path.stat().st_mtime_ns if path.exists() else None

    # ------------------------------------------------------------------ io

    @classmethod
    def open(cls, path: str | Path, create: bool = False) -> "Notebook":
        p = Path(path).expanduser().resolve()
        if p.suffix.lower() != ".ipynb":
            raise ColabMCPError(
                Stage.NOTEBOOK,
                f"'{p}' isn't a notebook.",
                fix="Use a path ending in .ipynb.",
            )
        if not p.exists():
            if not create:
                raise ColabMCPError(
                    Stage.NOTEBOOK,
                    f"Notebook '{p}' does not exist.",
                    fix="Check the path, or call `open_notebook` with create=True to make a new one.",
                )
            p.parent.mkdir(parents=True, exist_ok=True)
            nb = new_notebook()
            nb.metadata["kernelspec"] = {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python",
            }
            nb.metadata["language_info"] = {"name": "python"}
            nb.metadata["colab"] = {"provenance": []}
            inst = cls(p, nb)
            inst.save()
            return inst
        return cls(p, cls._read(p))

    @staticmethod
    def _read(p: Path) -> NotebookNode:
        try:
            nb = nbformat.read(str(p), as_version=4)
        except Exception as e:
            raise ColabMCPError(
                Stage.NOTEBOOK,
                f"Couldn't parse '{p}' as a Jupyter notebook.",
                fix="Make sure it's a valid .ipynb (JSON) file.",
                details=repr(e),
            ) from e
        # give every cell a stable id (nbformat >= 4.5)
        if nb.nbformat_minor < 5:
            nb.nbformat_minor = 5
        for cell in nb.cells:
            if not cell.get("id"):
                cell["id"] = os.urandom(4).hex()
        return nb

    def refresh(self) -> None:
        """Re-read from disk if someone else changed the file."""
        if not self.path.exists():
            raise ColabMCPError(
                Stage.NOTEBOOK,
                f"Notebook '{self.path}' was deleted or moved.",
                fix="Call `open_notebook` with its new path (or create=True to recreate it).",
            )
        mtime = self.path.stat().st_mtime_ns
        if mtime != self._mtime:
            self.nb = self._read(self.path)
            self._mtime = mtime

    def save(self) -> None:
        data = nbformat.writes(self.nb)
        fd, tmp = tempfile.mkstemp(
            dir=self.path.parent, prefix=".colab-mcp-", suffix=".ipynb"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(data)
            os.replace(tmp, self.path)
        except PermissionError as e:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise ColabMCPError(
                Stage.NOTEBOOK,
                f"Couldn't save '{self.path}' (permission denied).",
                fix="Close any program locking the file (e.g. Excel/antivirus) or pick another folder.",
                details=repr(e),
            ) from e
        self._mtime = self.path.stat().st_mtime_ns

    # --------------------------------------------------------------- cells

    @property
    def cells(self) -> list[NotebookNode]:
        return self.nb.cells

    def index_of(self, ref: CellRef) -> int:
        n = len(self.cells)
        if isinstance(ref, str) and ref.lstrip("-").isdigit():
            ref = int(ref)
        if isinstance(ref, int):
            idx = ref + n if ref < 0 else ref
            if not 0 <= idx < n:
                raise ColabMCPError(
                    Stage.NOTEBOOK,
                    f"Cell index {ref} is out of range - the notebook has {n} cell(s) (valid: 0..{n - 1}).",
                    fix="Call `list_cells` to see current indices.",
                )
            return idx
        for i, c in enumerate(self.cells):
            if c.get("id") == ref:
                return i
        raise ColabMCPError(
            Stage.NOTEBOOK,
            f"No cell with id '{ref}'.",
            fix="Call `list_cells` to see cell ids.",
        )

    def cell(self, ref: CellRef) -> NotebookNode:
        return self.cells[self.index_of(ref)]

    def add(
        self, source: str, cell_type: str = "code", position: int | None = None
    ) -> int:
        if cell_type not in CELL_TYPES:
            raise ColabMCPError(
                Stage.NOTEBOOK,
                f"Unknown cell_type '{cell_type}'.",
                fix=f"Use one of {CELL_TYPES}.",
            )
        maker = {
            "code": new_code_cell,
            "markdown": new_markdown_cell,
            "raw": new_raw_cell,
        }[cell_type]
        cell = maker(source=source)
        cell["id"] = os.urandom(4).hex()
        n = len(self.cells)
        if position is None or position >= n:
            idx = n
        else:
            idx = position + n + 1 if position < 0 else position
            idx = max(0, min(idx, n))
        self.cells.insert(idx, cell)
        return idx

    def edit(
        self, ref: CellRef, source: str | None = None, cell_type: str | None = None
    ) -> int:
        idx = self.index_of(ref)
        cell = self.cells[idx]
        if cell_type and cell_type != cell.cell_type:
            if cell_type not in CELL_TYPES:
                raise ColabMCPError(
                    Stage.NOTEBOOK,
                    f"Unknown cell_type '{cell_type}'.",
                    fix=f"Use one of {CELL_TYPES}.",
                )
            maker = {
                "code": new_code_cell,
                "markdown": new_markdown_cell,
                "raw": new_raw_cell,
            }[cell_type]
            new = maker(source=cell.source if source is None else source)
            new["id"] = cell.get("id") or os.urandom(4).hex()
            self.cells[idx] = new
            return idx
        if source is not None:
            cell.source = source
            if cell.cell_type == "code":
                # outputs no longer match the code
                cell.outputs = []
                cell.execution_count = None
        return idx

    def replace_in_cell(self, ref: CellRef, old: str, new: str) -> int:
        idx = self.index_of(ref)
        src = self.cells[idx].source
        count = src.count(old)
        if count == 0:
            raise ColabMCPError(
                Stage.NOTEBOOK,
                f"Text to replace was not found in cell {idx}.",
                fix="Call `get_cell` to see the exact current source.",
            )
        if count > 1:
            raise ColabMCPError(
                Stage.NOTEBOOK,
                f"Text to replace appears {count} times in cell {idx}.",
                fix="Include more surrounding text so it's unique.",
            )
        return self.edit(idx, source=src.replace(old, new))

    def delete(self, ref: CellRef) -> NotebookNode:
        return self.cells.pop(self.index_of(ref))

    def move(self, ref: CellRef, to: int) -> int:
        idx = self.index_of(ref)
        cell = self.cells.pop(idx)
        n = len(self.cells)
        to = to + n + 1 if to < 0 else to
        to = max(0, min(to, n))
        self.cells.insert(to, cell)
        return to

    def set_outputs(
        self, cell_id: str, outputs: list[dict[str, Any]], execution_count: int | None
    ) -> bool:
        """Write execution results into a cell (found by id, so moves don't matter)."""
        for c in self.cells:
            if c.get("id") == cell_id and c.cell_type == "code":
                c.outputs = [nbformat.from_dict(o) for o in outputs]
                c.execution_count = execution_count
                return True
        return False

    def clear_outputs(self, ref: CellRef | None = None) -> None:
        targets = [self.cell(ref)] if ref is not None else self.cells
        for c in targets:
            if c.cell_type == "code":
                c.outputs = []
                c.execution_count = None

    def set_colab_runtime_metadata(self, accelerator: str, high_ram: bool) -> None:
        """So that opening this notebook in Colab picks the same runtime type."""
        md = self.nb.metadata
        colab = md.setdefault("colab", {})
        if accelerator == "NONE":
            md.pop("accelerator", None)
            colab.pop("gpuType", None)
        else:
            is_tpu = accelerator.startswith("V") and accelerator[1:2].isdigit()
            md["accelerator"] = "TPU" if is_tpu else "GPU"
            colab["gpuType"] = accelerator
        if high_ram:
            colab["machine_shape"] = "hm"
        else:
            colab.pop("machine_shape", None)

    # ------------------------------------------------------------- display

    def summary(self, include_source: bool = True, max_lines: int = 6) -> str:
        lines = [f"Notebook: {self.path}  ({len(self.cells)} cells)"]
        for i, c in enumerate(self.cells):
            flag = ""
            if c.cell_type == "code":
                err = error_summary(c.get("outputs") or [])
                ec = c.get("execution_count")
                flag = f" [ran #{ec}]" if ec else " [not run]"
                if err:
                    flag += f" [ERROR {err[:80]}]"
            lines.append(f"--- [{i}] {c.cell_type} id={c.get('id')}{flag}")
            if include_source:
                src = c.source.splitlines()
                shown = src[:max_lines]
                lines.extend("    " + s for s in shown)
                if len(src) > max_lines:
                    lines.append(f"    ... ({len(src) - max_lines} more lines)")
        if not self.cells:
            lines.append("(empty - use `add_cell` to add one)")
        return "\n".join(lines)

    def cell_text(self, idx: int) -> str:
        from colab_mcp.outputs import outputs_to_text

        c = self.cells[idx]
        head = f"[{idx}] {c.cell_type} id={c.get('id')}"
        if c.cell_type == "code":
            head += f" execution_count={c.get('execution_count')}"
        body = f"{head}\n--- source ---\n{c.source}"
        if c.cell_type == "code" and c.get("outputs"):
            body += "\n--- outputs ---\n" + strip_ansi(outputs_to_text(c.outputs))
        return body

import os
import time

import pytest

from colab_mcp.api import explain_google_error, norm_accel
from colab_mcp.errors import ColabMCPError, RuntimeNotFoundError, Stage
from colab_mcp.notebook import Notebook
from colab_mcp.outputs import outputs_to_text


def info(reason, **meta):
    return [
        {
            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
            "reason": reason,
            "metadata": meta,
        }
    ]


@pytest.mark.parametrize(
    "raw,expected", [("v5e-1", "V5E1"), ("cpu", "NONE"), (None, "NONE"), ("t4", "T4")]
)
def test_norm_accel(raw, expected):
    assert norm_accel(raw) == expected


def test_error_messages_carry_stage_and_fix():
    e = ColabMCPError(Stage.RUNTIME, "boom", fix="do x", details="d")
    assert str(e) == "[runtime] boom\nHow to fix: do x\nDetails: d"


@pytest.mark.parametrize(
    "status,error,needle",
    [
        (
            403,
            {
                "status": "PERMISSION_DENIED",
                "message": "m",
                "details": info("ACCESS_TOKEN_SCOPE_INSUFFICIENT"),
            },
            "Colab permission",
        ),
        (
            None,
            {"code": 9, "message": "m", "details": info("TOO_MANY_ACTIVE_RUNTIMES")},
            "maximum number",
        ),
        (None, {"code": 9, "message": "m", "details": info("DENYLISTED")}, "blocked"),
        (None, {"code": 9, "message": "no machines"}, "no T4 machines"),
        (401, {"message": "m"}, "rejected your login"),
        (503, {"message": "m"}, "temporary"),
    ],
)
def test_google_errors_are_translated(status, error, needle):
    e = explain_google_error(
        status, error, action="Creating", requested_accelerator="T4"
    )
    assert needle in str(e)


def test_404_is_runtime_not_found():
    e = explain_google_error(
        404, {"status": "NOT_FOUND", "message": "x"}, action="Fetching runtime"
    )
    assert isinstance(e, RuntimeNotFoundError) and "start_runtime" in str(e)


def test_notebook_editing(tmp_path):
    nb = Notebook.open(tmp_path / "a.ipynb", create=True)
    nb.add("a = 1")
    nb.add("b = 2")
    nb.add("# hi", "markdown", position=0)
    assert [c.cell_type for c in nb.cells] == ["markdown", "code", "code"]
    cid = nb.cells[2]["id"]
    assert nb.index_of(cid) == 2 and nb.index_of(-1) == 2 and nb.index_of("1") == 1
    with pytest.raises(ColabMCPError, match="out of range"):
        nb.index_of(3)
    with pytest.raises(ColabMCPError, match="appears 2 times"):
        nb.add("x\nx")
        nb.replace_in_cell(-1, "x", "y")
    nb.edit(0, cell_type="code")
    assert nb.cells[0].cell_type == "code" and nb.cells[0].source == "# hi"
    nb.save()
    # ids are stable across reload
    again = Notebook.open(tmp_path / "a.ipynb")
    assert again.cells[2]["id"] == cid


def test_external_edits_are_picked_up(tmp_path):
    p = tmp_path / "b.ipynb"
    nb = Notebook.open(p, create=True)
    other = Notebook.open(p)
    other.add("from elsewhere")
    time.sleep(0.01)
    other.save()
    os.utime(p, ns=(time.time_ns(), time.time_ns() + 10_000_000))
    nb.refresh()
    assert nb.cells[0].source == "from elsewhere"


def test_not_a_notebook(tmp_path):
    with pytest.raises(ColabMCPError, match="isn't a notebook"):
        Notebook.open(tmp_path / "x.py", create=True)
    with pytest.raises(ColabMCPError, match="does not exist"):
        Notebook.open(tmp_path / "missing.ipynb")


def test_progress_bars_are_collapsed():
    out = [
        {"output_type": "stream", "name": "stdout", "text": "10%\r50%\r100%\ndone\n"}
    ]
    assert outputs_to_text(out) == "100%\ndone"

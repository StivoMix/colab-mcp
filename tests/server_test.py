"""End-to-end tests: MCP client -> server tools -> fake Colab API -> fake Jupyter kernel."""

import json

import httpx
import nbformat
import pytest
from fastmcp import Client

from colab_mcp.api import CLIENT_AGENT, CLIENT_AGENT_HEADER
from colab_mcp.config import Settings
from colab_mcp.errors import AuthRequiredError, Stage
from colab_mcp.server import build_server
from fakes import FakeColabApi, FakeCreds, FakeJupyter


@pytest.fixture
async def jupyter():
    async with FakeJupyter() as j:
        yield j


@pytest.fixture
def colab(jupyter):
    return FakeColabApi(jupyter.url)


def make_server(tmp_path, colab, jupyter, signed_in=True):
    settings = Settings(
        home=tmp_path / "home",
        workdir=tmp_path,
        client_secrets_env=str(tmp_path / "nope.json"),
    )
    mcp, app = build_server(settings)

    async def fake_get_credentials(interactive=True):
        if not signed_in:
            raise AuthRequiredError(
                Stage.AUTH,
                "You are not signed in to Google.",
                fix="Call the `login` tool.",
            )
        return FakeCreds()

    app.auth.get_credentials = fake_get_credentials
    app.api._client = httpx.AsyncClient(
        transport=colab.transport(), headers={CLIENT_AGENT_HEADER: CLIENT_AGENT}
    )
    app.runtime.jupyter_transport = jupyter.transport()
    return mcp, app


def text(result) -> str:
    return "\n".join(c.text for c in result.content if c.type == "text")


async def call(c, tool, /, **args):
    return await c.call_tool(tool, args, raise_on_error=False)


async def test_notebook_flow_runs_cells_on_auto_started_runtime(
    tmp_path, colab, jupyter
):
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        r = await call(c, "open_notebook", path="work/demo.ipynb", create=True)
        assert not r.is_error, text(r)
        assert (tmp_path / "work" / "demo.ipynb").exists()

        r = await call(c, "add_cell", source="x = 40\nprint('hello')", run=True)
        assert not r.is_error, text(r)
        assert "finished OK" in text(r) and "hello" in text(r)
        assert len(colab.runtimes) == 1  # a runtime was created automatically

        r = await call(c, "add_cell", source="x + 2", run=True)
        assert "42" in text(r)

        r = await call(
            c, "add_cell", source="# Title", cell_type="markdown", position=0
        )
        assert "index 0" in text(r)

        # outputs were written back into the .ipynb on disk
        nb = nbformat.read(str(tmp_path / "work" / "demo.ipynb"), as_version=4)
        assert [cell.cell_type for cell in nb.cells] == ["markdown", "code", "code"]
        assert nb.cells[2].outputs[0]["data"]["text/plain"] == "42"
        assert nb.cells[1].outputs[0]["text"] == "hello\n"

        r = await call(c, "list_cells")
        assert "[2] code" in text(r) and "ran #" in text(r)

        r = await call(c, "edit_cell", cell=-1, source="x * 2", run=True)
        assert "80" in text(r)
        r = await call(c, "replace_in_cell", cell=-1, old_text="* 2", new_text="* 3")
        assert not r.is_error
        r = await call(c, "run_cells")
        assert "120" in text(r)

        r = await call(c, "move_cell", cell=0, to=-1)
        assert "index 2" in text(r)
        r = await call(c, "delete_cell", cell=-1)
        assert "Deleted markdown" in text(r)

        r = await call(c, "get_cell", cell=5)
        assert r.is_error and "out of range" in text(r) and "list_cells" in text(r)


async def test_errors_are_readable_not_false(tmp_path, colab, jupyter):
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        r = await call(c, "execute_code", code="1/0")
        t = text(r)
        assert "FAILED after" in t and "with ZeroDivisionError: division by zero" in t
        assert "\x1b[" not in t  # ANSI colors stripped from traceback

        r = await call(c, "run_cell", cell=0)
        assert (
            r.is_error
            and "[notebook] No notebook is open" in text(r)
            and "open_notebook" in text(r)
        )


async def test_long_running_code_returns_and_can_be_awaited(tmp_path, colab, jupyter):
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        r = await call(c, "execute_code", code="SLEEP 1.5", timeout=1)
        t = text(r)
        assert "STILL RUNNING" in t
        ex_id = t.split("execution_id=")[1].split(".")[0]
        r = await call(c, "wait_for_execution", execution_id=ex_id, timeout=10)
        assert "finished OK" in text(r) and "woke up" in text(r)


async def test_interrupt_stops_running_code(tmp_path, colab, jupyter):
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        r = await call(c, "execute_code", code="SLEEP 30", timeout=1)
        ex_id = text(r).split("execution_id=")[1].split(".")[0]
        r = await call(c, "interrupt_kernel")
        assert not r.is_error
        r = await call(c, "wait_for_execution", execution_id=ex_id, timeout=10)
        assert "KeyboardInterrupt" in text(r)
        assert jupyter.interrupts == 1


async def test_plots_come_back_as_images(tmp_path, colab, jupyter):
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        r = await call(c, "execute_code", code="PLOT")
        assert any(c.type == "image" for c in r.content)


async def test_browser_only_features_fail_fast_with_an_explanation(
    tmp_path, colab, jupyter
):
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        t = text(await call(c, "execute_code", code="DRIVE", timeout=10))
        assert "FAILED" in t and "needs the Colab web page" in t
        assert t.count("NOTE:") == 1 and "set_env" in t
        assert jupyter.interrupts == 0  # answered, not killed


async def test_change_runtime_type_and_eligibility(tmp_path, colab, jupyter):
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        await call(c, "open_notebook", path="nb.ipynb", create=True)
        r = await call(c, "start_runtime")
        assert "CPU" in text(r)
        first = list(colab.runtimes)

        r = await call(c, "change_runtime_type", accelerator="t4")
        assert not r.is_error, text(r)
        assert "T4" in text(r)
        assert (
            list(colab.runtimes) != first and len(colab.runtimes) == 1
        )  # old one deleted
        nb = json.loads((tmp_path / "nb.ipynb").read_text())
        assert (
            nb["metadata"]["colab"]["gpuType"] == "T4"
            and nb["metadata"]["accelerator"] == "GPU"
        )

        r = await call(c, "change_runtime_type", accelerator="A100", high_ram=True)
        assert r.is_error and "isn't eligible" in text(r)
        assert (
            len(colab.runtimes) == 1
        )  # validation happened before tearing anything down

        r = await call(c, "start_runtime", accelerator="Z9000")
        assert r.is_error and "not a Colab runtime type" in text(r) and "T4" in text(r)

        r = await call(c, "start_runtime", accelerator="NONE")
        assert r.is_error and "change_runtime_type" in text(r)


async def test_runtime_survives_server_restart(tmp_path, colab, jupyter):
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        await call(c, "execute_code", code="y = 7")
    creates = colab.calls.count("POST /v1beta/runtimes")

    mcp2, app2 = make_server(tmp_path, colab, jupyter)
    async with Client(mcp2) as c:
        r = await call(c, "execute_code", code="y")
        assert "7" in text(r)
    assert (
        colab.calls.count("POST /v1beta/runtimes") == creates
    )  # reused, not re-created


async def test_api_failures_explain_the_fix(tmp_path, colab, jupyter):
    mcp, app = make_server(tmp_path, colab, jupyter)
    colab.http_error = (
        403,
        {
            "error": {
                "code": 403,
                "status": "PERMISSION_DENIED",
                "message": "Colaboratory API has not been used in project 123",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                        "reason": "SERVICE_DISABLED",
                        "metadata": {
                            "activationUrl": "https://console.developers.google.com/apis/api/x?project=123"
                        },
                    }
                ],
            }
        },
    )
    async with Client(mcp) as c:
        r = await call(c, "execute_code", code="1")
        t = text(r)
        assert r.is_error
        assert "Colab API is not enabled" in t and "project=123" in t


async def test_quota_error_from_operation(tmp_path, colab, jupyter):
    mcp, app = make_server(tmp_path, colab, jupyter)
    colab.create_error = {
        "code": 9,
        "message": "nope",
        "details": [
            {
                "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                "reason": "QUOTA_EXCEEDED_USAGE_TIME",
            }
        ],
    }
    async with Client(mcp) as c:
        r = await call(c, "start_runtime", accelerator="T4")
        assert r.is_error and "usage limit" in text(r) and "[runtime]" in text(r)
        r = await call(c, "status")
        assert "Last error" in text(r)


async def test_not_signed_in_is_explained(tmp_path, colab, jupyter):
    mcp, app = make_server(tmp_path, colab, jupyter, signed_in=False)
    async with Client(mcp) as c:
        r = await call(c, "execute_code", code="1")
        assert r.is_error and "[auth]" in text(r) and "login" in text(r)
        r = await call(c, "status")
        assert not r.is_error and "MISSING" in text(r)


async def test_files_roundtrip(tmp_path, colab, jupyter):
    mcp, app = make_server(tmp_path, colab, jupyter)
    src = tmp_path / "data.csv"
    src.write_text("a,b\n1,2\n")
    async with Client(mcp) as c:
        r = await call(
            c, "upload_file", local_path=str(src), remote_path="/content/in/data.csv"
        )
        assert not r.is_error, text(r)
        r = await call(c, "list_runtime_files", path="/content/in")
        assert "/content/in/data.csv" in text(r), text(r)
        r = await call(
            c, "download_file", remote_path="in/data.csv", local_path="out/copy.csv"
        )
        assert (tmp_path / "out" / "copy.csv").read_text() == "a,b\n1,2\n"
        r = await call(c, "download_file", remote_path="missing.bin")
        assert r.is_error and "does not exist" in text(r)


async def test_restart_kernel_clears_state(tmp_path, colab, jupyter):
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        await call(c, "execute_code", code="z = 1")
        r = await call(c, "restart_kernel")
        assert not r.is_error, text(r)
        r = await call(c, "execute_code", code="z")
        assert "NameError" in text(r)

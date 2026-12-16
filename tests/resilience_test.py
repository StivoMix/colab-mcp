"""Lost replies, killed servers, dropped connections, queueing, jobs.

Each test here corresponds to something that went wrong in a real ML session.
"""

import asyncio
import re

import pytest
from fastmcp import Client

from colab_mcp import vm_helper
from colab_mcp.journal import Journal
from colab_mcp.outputs import outputs_to_text
from server_test import call, colab, jupyter, make_server, text  # noqa: F401


def exec_id(result) -> str:
    return re.search(r"execution_id=(\w+)", text(result)).group(1)


async def until(condition, seconds=8.0):
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.02)


def kill(app) -> None:
    """What a killed process leaves behind: nothing flushed, sockets cut, locks freed."""
    rt = app.runtime
    for t in (rt._refresh_task, rt._reconnect_task):
        if t:
            t.cancel()
    for k in (rt.kernel, rt.ops._kernel):
        if k:
            k.on_disconnect = k.on_change = None
            if k._reader:
                k._reader.cancel()
            if k._ws:
                k._ws.transport.abort()
    if rt._flush_handle:
        rt._flush_handle.cancel()
    rt._dirty.clear()
    rt.kernel = rt.server = None
    rt.journal.release()


async def test_killed_server_resumes_running_code(tmp_path, colab, jupyter):  # noqa: F811
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        await call(c, "open_notebook", path="nb.ipynb", create=True)
        r = await call(c, "add_cell", source="TICK 25", run=True, timeout=0.5)
        assert "STILL RUNNING" in text(r)
        eid = exec_id(r)
        kill(app)

    await asyncio.sleep(0.5)  # output nobody is listening to
    mcp2, _ = make_server(tmp_path, colab, jupyter)
    async with Client(mcp2) as c:
        t = text(await call(c, "status"))
        assert "reattached" in t and eid in t and "Kernel: busy" in t and "TICK 25" in t

        t = text(await call(c, "wait_for_execution", execution_id=eid, timeout=10))
        assert "finished OK" in t and "tick 24" in t and "restarted while" in t
    assert jupyter.executed.count("TICK 25") == 1  # never re-run
    assert colab.calls.count("POST /v1beta/runtimes") == 1
    assert "tick 24" in (tmp_path / "nb.ipynb").read_text()  # cell outputs saved too


async def test_result_of_a_lost_reply_survives_restart(tmp_path, colab, jupyter):  # noqa: F811
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        eid = exec_id(await call(c, "execute_code", code="print('precious')"))
        kill(app)
    mcp2, _ = make_server(tmp_path, colab, jupyter)
    async with Client(mcp2) as c:
        t = text(await call(c, "list_executions"))
        assert eid in t and ": ok" in t and "print('precious')" in t
        assert "precious" in text(await call(c, "wait_for_execution", execution_id=eid))


async def test_missed_result_is_reported_honestly(tmp_path, colab, jupyter):  # noqa: F811
    jupyter.buffering = False
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        eid = exec_id(await call(c, "execute_code", code="SLEEP 0.6", timeout=0.2))
        kill(app)
    await asyncio.sleep(0.8)
    mcp2, _ = make_server(tmp_path, colab, jupyter)
    async with Client(mcp2) as c:
        r = await call(c, "wait_for_execution", execution_id=eid, timeout=15)
        assert "final result was not received" in text(r)


async def test_dropped_websocket_is_invisible(tmp_path, colab, jupyter):  # noqa: F811
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        first = exec_id(await call(c, "execute_code", code="TICK 15", timeout=0.3))
        second = exec_id(await call(c, "execute_code", code="print('next')", timeout=0))
        jupyter.drop_connections()
        t = text(await call(c, "wait_for_execution", execution_id=first, timeout=10))
        assert "finished OK" in t and "tick 14" in t
        t = text(await call(c, "wait_for_execution", execution_id=second, timeout=10))
        assert "next" in t


async def test_waits_are_capped(tmp_path, colab, jupyter):  # noqa: F811
    mcp, app = make_server(tmp_path, colab, jupyter)
    app.settings.max_wait = 1
    async with Client(mcp) as c:
        async with asyncio.timeout(5):
            r = await call(c, "execute_code", code="SLEEP 30", timeout=1800)
        assert not r.is_error and "STILL RUNNING" in text(r)


async def test_slow_start_is_not_aborted_or_repeated(tmp_path, colab, jupyter):  # noqa: F811
    mcp, app = make_server(tmp_path, colab, jupyter)
    app.settings.max_wait = 0.2
    create = app.api.create_runtime

    async def slow(spec):
        await asyncio.sleep(0.6)
        return await create(spec)

    app.api.create_runtime = slow
    async with Client(mcp) as c:
        r = await call(c, "start_runtime")
        assert r.is_error and "still in progress" in text(r)
        await asyncio.sleep(0.8)
        assert "Kernel: idle" in text(await call(c, "start_runtime"))
    assert colab.calls.count("POST /v1beta/runtimes") == 1


async def test_queueing_is_visible_and_cancellable(tmp_path, colab, jupyter):  # noqa: F811
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        running = exec_id(await call(c, "execute_code", code="SLEEP 2", timeout=0.2))
        r = await call(c, "execute_code", code="print('dropped')", timeout=0.1)
        assert "QUEUED" in text(r) and running in text(r)
        dropped = exec_id(r)
        kept = exec_id(await call(c, "execute_code", code="print('kept')", timeout=0))
        assert f"Queued: execution {kept}" in text(await call(c, "status"))

        r = await call(c, "cancel_execution", execution_id=dropped)
        assert "before it started" in text(r) and jupyter.interrupts == 0
        # cancelling the running one lets the next in line go ahead
        r = await call(c, "cancel_execution", execution_id=running)
        assert "Interrupt sent" in text(r)
        t = text(await call(c, "wait_for_execution", execution_id=kept, timeout=5))
        assert "finished OK" in t and "kept" in t
    assert "print('dropped')" not in jupyter.executed


async def test_interrupt_kernel_drops_the_queue(tmp_path, colab, jupyter):  # noqa: F811
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        await call(c, "execute_code", code="SLEEP 20", timeout=0.2)
        await call(c, "execute_code", code="print('no')", timeout=0)
        assert "dropped 1" in text(await call(c, "interrupt_kernel"))
        await until(lambda: app.runtime.kernel.current is None)
    assert "print('no')" not in jupyter.executed


async def test_run_cells_continues_in_order_and_stops_on_error(
    tmp_path,
    colab,  # noqa: F811
    jupyter,  # noqa: F811
):
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        await call(c, "open_notebook", path="nb.ipynb", create=True)
        for src in ("SLEEP 0.5", "1/0", "print('after')"):
            await call(c, "add_cell", source=src)
        r = await call(c, "run_cells", timeout=0.1)
        assert "[0] is STILL RUNNING" in text(r) and "Still queued" in text(r)
        await until(lambda: "1/0" in jupyter.executed)
        await until(lambda: not app.runtime.kernel.queue)
        t = text(await call(c, "run_cells", timeout=10))
        assert "ZeroDivisionError" in t and "[2] was cancelled" in t
        assert "print('after')" not in jupyter.executed
        r = await call(c, "run_cells", timeout=10, stop_on_error=False)
        assert "after" in text(r)


async def test_shell_magic_is_not_interrupted(tmp_path, colab, jupyter):  # noqa: F811
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        t = text(await call(c, "execute_code", code="!ls"))
        assert "finished OK" in t and "sample_data" in t and "NOTE" not in t
    assert jupyter.interrupts == 0


async def test_kernel_crash_is_explained(tmp_path, colab, jupyter):  # noqa: F811
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        assert "out of memory" in text(await call(c, "execute_code", code="CRASH"))


async def test_shell_and_jobs_work_while_kernel_is_busy(tmp_path, colab, jupyter):  # noqa: F811
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        await call(c, "execute_code", code="SLEEP 30", timeout=0.1)
        t = text(await call(c, "run_shell", command="false"))
        assert "exited with code 3" in t and "stdout" in t and "a warning" in t

        t = text(await call(c, "run_background", command="long train", name="my run"))
        job = re.search(r"my-run-\w+", t).group(0)
        assert "RUNNING" in t
        kill(app)

    mcp2, _ = make_server(tmp_path, colab, jupyter)
    async with Client(mcp2) as c:
        t = text(await call(c, "status"))
        assert job in t and "Background jobs" in t
        assert "epoch 1" in text(await call(c, "job_status", job_id=job))
        assert "was stopped" in text(await call(c, "stop_job", job_id=job))
        r = await call(c, "job_status", job_id="nope")
        assert r.is_error and "list_jobs" in text(r)


async def test_set_env_keeps_secrets_out_of_chat_and_disk(tmp_path, colab, jupyter):  # noqa: F811
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        r = await call(c, "set_env", name="HF_TOKEN")
        assert r.is_error and "secrets.env" in text(r)
        app.settings.ensure_dirs()
        app.settings.secrets_path.write_text('# mine\nHF_TOKEN="hf_s3cret"\n')
        r = await call(c, "set_env", name="HF_TOKEN")
        assert "Set HF_TOKEN" in text(r) and "s3cret" not in text(r)
        before = len(jupyter.silent)
        await call(c, "execute_code", code="1")
        assert len(jupyter.silent) == before + 1  # env loaded into the main kernel
    assert jupyter.env == {"HF_TOKEN": "hf_s3cret"}
    for f in (app.settings.home / "executions").iterdir():
        assert "s3cret" not in f.read_text()


async def test_start_and_attach_are_unambiguous(tmp_path, colab, jupyter):  # noqa: F811
    mcp, app = make_server(tmp_path, colab, jupyter)
    colab.runtimes["other"] = colab._runtime("other", colab.specs[1]["key"])
    async with Client(mcp) as c:
        t = text(await call(c, "start_runtime"))
        assert "created a new runtime" in t and "Free tier" in t
        assert "WARNING" in t and "runtimes/other" in t
        assert "nothing new was started" in text(await call(c, "start_runtime"))
        t = text(await call(c, "attach_runtime", runtime_id="other"))
        assert "runtimes/other (T4)" in t and len(colab.runtimes) == 2
        r = await call(c, "attach_runtime", runtime_id="ghost")
        assert r.is_error
        assert "runtimes/other" in text(await call(c, "status"))  # unaffected


async def test_status_never_creates_a_runtime(tmp_path, colab, jupyter):  # noqa: F811
    mcp, app = make_server(tmp_path, colab, jupyter)
    async with Client(mcp) as c:
        assert "Runtime: none" in text(await call(c, "status"))
    assert not colab.runtimes


def test_two_live_servers_never_share_a_session(tmp_path):
    a, b = Journal(tmp_path), Journal(tmp_path)
    first = a.claim_session("rt", "k")
    assert b.claim_session("rt", "k") != first
    a.release()  # process died
    c = Journal(tmp_path)
    assert c.claim_session("rt", "k") == first
    assert Journal(tmp_path).claim_session("other-rt", "k2") != first
    for j in (b, c):
        j.release()


def test_repeated_lines_are_folded():
    out = [{"output_type": "stream", "name": "stdout", "text": "warn\n" * 6 + "end\n"}]
    assert outputs_to_text(out) == "warn\n[previous line repeated 5 more times]\nend"


def test_job_log_tail_survives_progress_bars_and_bad_bytes(tmp_path):
    log = tmp_path / "out.log"
    log.write_bytes(b"start\n 10%|\xe2\x96\r 50%|\xff\r100%|done\nlast\n\n")
    assert vm_helper._tail(str(log), 2) == ("100%|done\nlast", log.stat().st_size, True)


@pytest.mark.parametrize("bad", ["../x", "a/b", "", "a b"])
def test_job_ids_cannot_escape_the_jobs_folder(bad):
    with pytest.raises(ValueError):
        vm_helper._job_dir(bad)

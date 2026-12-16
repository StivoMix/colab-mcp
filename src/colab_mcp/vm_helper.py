"""Runs ON THE COLAB VM (Linux), not locally: jobs.py sends this file's source to a helper
kernel. Standard library only, and nothing here may import colab_mcp.

Each job is a folder: meta.json, cmd.sh, out.log, (err.log), and exit_code once finished.
Jobs run in their own process group, detached from every kernel.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import time

ROOT = "/root/.colab-mcp"
TAIL_BYTES = 256 * 1024


def _read(path, default=None):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return default


def _job_dir(job_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
        raise ValueError(f"bad job id {job_id!r}")
    return f"{ROOT}/jobs/{job_id}"


def _env():
    return json.loads(_read(f"{ROOT}/env.json") or "{}")


def _proc_start(pid):
    """Start time of a live process (guards against pid reuse), None if dead/zombie."""
    stat = _read(f"/proc/{pid}/stat")
    if not stat:
        return None
    fields = stat.rsplit(")", 1)[-1].split()
    return None if fields[0] == "Z" else fields[19]


def _tail(path, lines):
    """Last lines of a log, with progress bars (carriage returns) collapsed."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(max(0, size - TAIL_BYTES))
            text = f.read().decode("utf-8", errors="replace")
    except OSError:
        return "", 0, False
    rows = []
    for row in text.replace("\r\n", "\n").split("\n"):
        parts = [x for x in row.split("\r") if x.strip()]
        rows.append(parts[-1] if parts else "")
    while rows and not rows[-1].strip():
        rows.pop()
    cut = size > TAIL_BYTES or len(rows) > lines
    return "\n".join(rows[-lines:]), size, cut


def start_job(job_id, command, cwd, name, split_stderr):
    d = _job_dir(job_id)
    if os.path.exists(f"{d}/meta.json"):  # retried request: don't start it twice
        return view_job(job_id, 20)
    if not os.path.isdir(cwd):
        raise FileNotFoundError(f"working directory {cwd} does not exist")
    os.makedirs(d, exist_ok=True)
    with open(f"{d}/cmd.sh", "w") as f:
        f.write(command + "\n")
    wrapper = 'bash "$0/cmd.sh"; echo $? > "$0/exit_code.tmp"; mv "$0/exit_code.tmp" "$0/exit_code"'
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg", **_env()}
    with open(f"{d}/out.log", "wb") as out, open(f"{d}/err.log", "wb") as err:
        p = subprocess.Popen(
            ["bash", "-c", wrapper, d],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err if split_stderr else subprocess.STDOUT,
            start_new_session=True,
        )
    meta = {
        "job_id": job_id,
        "name": name,
        "command": command,
        "cwd": cwd,
        "pid": p.pid,
        "proc_start": _proc_start(p.pid),
        "started_at": time.time(),
        "split_stderr": split_stderr,
    }
    with open(f"{d}/meta.tmp", "w") as f:
        json.dump(meta, f)
    os.replace(f"{d}/meta.tmp", f"{d}/meta.json")
    return view_job(job_id, 20)


def view_job(job_id, lines):
    d = _job_dir(job_id)
    raw = _read(f"{d}/meta.json")
    if raw is None:
        return None
    meta = json.loads(raw)
    start = _proc_start(meta["pid"])
    alive = start is not None and start == meta["proc_start"]
    code = _read(f"{d}/exit_code")  # after the liveness check, so a finish isn't missed
    end = time.time()
    if os.path.exists(f"{d}/stopped"):
        status, end = "stopped", os.path.getmtime(f"{d}/stopped")
    elif code is not None:
        status, end = "exited", os.path.getmtime(f"{d}/exit_code")
    else:
        status = "running" if alive else "killed"
    out, size, cut = _tail(f"{d}/out.log", lines)
    err, err_size, err_cut = _tail(f"{d}/err.log", lines)
    if status == "killed":
        end = os.path.getmtime(f"{d}/out.log")
    return {
        "job_id": job_id,
        "name": meta["name"],
        "command": meta["command"],
        "status": status,
        "exit_code": int(code) if code is not None and status == "exited" else None,
        "elapsed": max(0.0, end - meta["started_at"]),
        "log": f"{d}/out.log",
        "err_log": f"{d}/err.log",
        "stdout": out,
        "stderr": err,
        "truncated": cut or err_cut,
        "log_bytes": size + err_size,
    }


def list_jobs():
    try:
        ids = os.listdir(f"{ROOT}/jobs")
    except OSError:
        return []
    jobs = [j for j in (view_job(i, 1) for i in ids) if j]
    return sorted(jobs, key=lambda j: j["elapsed"])


def stop_job(job_id):
    job = view_job(job_id, 20)
    if job is None or job["status"] != "running":
        return job
    d = _job_dir(job_id)
    pid = json.loads(_read(f"{d}/meta.json"))["pid"]
    open(f"{d}/stopped", "w").close()
    for sig, wait in ((signal.SIGTERM, 5), (signal.SIGKILL, 2)):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            break
        deadline = time.time() + wait
        while time.time() < deadline:
            time.sleep(0.1)
            try:
                os.waitpid(pid, os.WNOHANG)  # reap, if it's our child
            except OSError:
                pass
            try:
                os.killpg(pid, 0)
            except OSError:
                break
        else:
            continue
        break
    return view_job(job_id, 20)


def set_env(values):
    """Merge variables into the file every job and the main kernel read. None removes."""
    env = {k: v for k, v in {**_env(), **values}.items() if v is not None}
    os.makedirs(ROOT, exist_ok=True)
    fd = os.open(f"{ROOT}/env.json", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(env, f)
    return sorted(env)


def hardware():
    rows = []
    total, used, _ = shutil.disk_usage("/content")
    rows.append(f"Disk: {used / 1e9:.1f} / {total / 1e9:.1f} GB used")
    mem = dict(re.findall(r"(\w+):\s+(\d+) kB", _read("/proc/meminfo", "")))
    if "MemTotal" in mem:
        total_kb = int(mem["MemTotal"])
        used_kb = total_kb - int(mem.get("MemAvailable", 0))
        rows.append(f"RAM: {used_kb / 1e6:.1f} / {total_kb / 1e6:.1f} GB used")
    gpu = ""
    if shutil.which("nvidia-smi"):
        gpu = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
    rows.append(f"GPU: {gpu or 'none'}")
    tpu = os.environ.get("TPU_NAME") or os.path.exists("/dev/accel0")
    rows.append(f"TPU: {'yes' if tpu else 'none'}")
    return "\n".join(rows)

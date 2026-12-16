"""colab-mcp: run code on Google Colab runtimes from Claude Code / Claude Desktop.

colab-mcp            start the MCP server (stdio) - this is what your MCP client runs
colab-mcp login      sign in to Google once (opens a browser)
colab-mcp doctor     check every setup step and say exactly what's wrong
colab-mcp logout     forget the cached login
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import datetime
import logging
import sys

from colab_mcp.config import Settings


def init_logging(settings: Settings, verbose: bool = False):
    settings.ensure_dirs()
    log_file = settings.log_dir / datetime.datetime.now().strftime(
        "colab-mcp.%Y-%m-%d_%H-%M-%S.log"
    )
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root.addHandler(fh)
    # stderr is shown in Claude's MCP logs; stdout is reserved for the protocol.
    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(logging.WARNING)
    sh.setFormatter(logging.Formatter("colab-mcp %(levelname)s: %(message)s"))
    root.addHandler(sh)
    # prune old logs
    logs = sorted(settings.log_dir.glob("colab-mcp.*.log"))
    for old in logs[:-20]:
        try:
            old.unlink()
        except OSError:
            pass
    return log_file


def _say(ok: bool | None, msg: str) -> None:
    mark = {True: "[ OK ]", False: "[FAIL]", None: "[ .. ]"}[ok]
    print(f"{mark} {msg}", flush=True)


async def _doctor(settings: Settings, start: bool) -> int:
    from colab_mcp.api import ColabApi
    from colab_mcp.auth import AuthManager
    from colab_mcp.errors import ColabMCPError
    from colab_mcp.kernel import Execution
    from colab_mcp.runtime import RuntimeManager

    auth = AuthManager(settings)
    api = ColabApi(settings, auth)
    rc = 0
    try:
        secrets = settings.client_secrets_path
        if secrets.exists():
            _say(True, f"OAuth client file found: {secrets}")
        else:
            _say(
                None,
                f"No OAuth client file at {secrets} (fine only if you use gcloud ADC)",
            )
        try:
            who = (
                await auth.get_credentials(interactive=False)
                and await auth.describe_account()
            )
            _say(True, f"Signed in: {who}")
        except ColabMCPError as e:
            _say(False, str(e))
            return 1
        try:
            specs = await api.list_runtime_specs()
            eligible = [s.label() for s in specs if s.eligible]
            _say(
                True,
                f"Colab API reachable. Runtime types you can use: {', '.join(eligible) or 'none?'}",
            )
        except ColabMCPError as e:
            _say(False, str(e))
            return 1
        if start:
            # separate state: the test runtime is deleted afterwards, the one in use must not be
            test = dataclasses.replace(settings, state_file="doctor-state.json")
            rm = RuntimeManager(test, auth, api)
            try:
                _say(None, "Starting a CPU runtime (up to ~3 min)...")
                await rm.ensure_ready(accelerator="NONE", interactive=False)
                _say(True, "Runtime up and kernel connected")
                ex = Execution(
                    code="import sys; print('python', sys.version.split()[0], 'on Colab')"
                )
                await rm.submit(ex)
                await asyncio.wait_for(ex.done.wait(), 120)
                from colab_mcp.outputs import outputs_to_text

                _say(ex.status == "ok", f"Ran code: {outputs_to_text(ex.outputs)}")
                rc = 0 if ex.status == "ok" else 1
            except (ColabMCPError, TimeoutError) as e:
                _say(False, str(e) or "timed out")
                rc = 1
            finally:
                try:
                    await rm.stop()
                    _say(True, "Test runtime stopped")
                except ColabMCPError as e:
                    _say(False, f"Couldn't stop test runtime: {e}")
        else:
            print(
                "\nEverything needed to create runtimes looks good. "
                "Run `colab-mcp doctor --start` to also spin up a CPU runtime and run code end-to-end."
            )
    finally:
        await api.aclose()
    return rc


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="colab-mcp",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="serve",
        choices=["serve", "login", "logout", "doctor"],
    )
    parser.add_argument(
        "--start", action="store_true", help="doctor: also start a runtime and run code"
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="login: print the URL instead of opening it",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    # legacy flags accepted for config compatibility
    parser.add_argument("-l", "--log", help=argparse.SUPPRESS)
    parser.add_argument(
        "-p", "--enable-proxy", action="store_true", help=argparse.SUPPRESS
    )
    args = parser.parse_args()

    settings = Settings()

    if args.command == "serve":
        log_file = init_logging(settings, args.verbose)
        from colab_mcp.server import build_server

        mcp, app = build_server(settings)
        app.log_file = log_file
        logging.getLogger(__name__).info("colab-mcp starting, logging to %s", log_file)
        mcp.run(show_banner=False)
        return

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)
    if args.command == "login":
        from colab_mcp.auth import AuthManager
        from colab_mcp.errors import ColabMCPError

        try:
            who = asyncio.run(
                AuthManager(settings).login(open_browser=not args.no_browser)
            )
        except ColabMCPError as e:
            print(e, file=sys.stderr)
            sys.exit(1)
        print(f"Signed in as {who}. Token cached in {settings.token_path}")
    elif args.command == "logout":
        from colab_mcp.auth import AuthManager

        print("Logged out." if AuthManager(settings).logout() else "No cached login.")
    elif args.command == "doctor":
        sys.exit(asyncio.run(_doctor(settings, args.start)))

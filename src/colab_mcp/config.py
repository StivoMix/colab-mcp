"""Settings, resolved from environment variables with sensible defaults.

All state lives in one folder (default ~/.colab-mcp, override with COLAB_MCP_HOME):

    client_secret.json   OAuth "Desktop app" client you download from Google Cloud
    token.json           cached login (created by `colab-mcp login`)
    state.json           the runtime this server is using, so restarts reconnect to it
    logs/                one log file per server run
    executions/          recent executions and their output, so a restart loses nothing
    sessions/            kernel session ids, for picking running code back up
    secrets.env          optional NAME=value lines for the `set_env` tool
    notebooks/           default location for notebooks created without a path
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


@dataclass
class Settings:
    home: Path = field(
        default_factory=lambda: Path(
            os.environ.get("COLAB_MCP_HOME", Path.home() / ".colab-mcp")
        ).expanduser()
    )
    # Explicit client secret path; falls back to <home>/client_secret.json.
    client_secrets_env: str | None = field(
        default_factory=lambda: os.environ.get("COLAB_MCP_CLIENT_SECRETS")
    )
    # Accelerator used when a tool needs a runtime and none is running yet.
    default_accelerator: str = field(
        default_factory=lambda: os.environ.get(
            "COLAB_MCP_DEFAULT_ACCELERATOR", "NONE"
        ).upper()
    )
    default_high_ram: bool = field(
        default_factory=lambda: _env_bool("COLAB_MCP_DEFAULT_HIGH_RAM", False)
    )
    # Start the default runtime in the background as soon as the server boots
    # (only if already logged in - it never opens a browser on its own at boot).
    eager_start: bool = field(
        default_factory=lambda: _env_bool("COLAB_MCP_EAGER_START", False)
    )
    # Delete the runtime when the server shuts down cleanly. Off by default so that
    # restarting Claude does not wipe your variables; the runtime idles out on its own.
    stop_on_exit: bool = field(
        default_factory=lambda: _env_bool("COLAB_MCP_STOP_ON_EXIT", False)
    )
    # Seconds the login tool waits for you to finish signing in in the browser.
    login_timeout: int = field(
        default_factory=lambda: _env_int("COLAB_MCP_LOGIN_TIMEOUT", 300)
    )

    # Longest any tool call blocks. MCP clients give up after a few minutes and then kill
    # the server, so long waits are always handed back as "still running".
    max_wait: int = field(default_factory=lambda: _env_int("COLAB_MCP_MAX_WAIT", 50))

    # Base folder for relative notebook paths (Claude Desktop's working dir is not useful).
    workdir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("COLAB_MCP_WORKDIR") or os.getcwd()
        ).expanduser()
    )

    state_file: str = "state.json"
    colab_api: str = "https://colaboratory.googleapis.com"
    colab_gapi: str = "https://colab.pa.googleapis.com"

    @property
    def client_secrets_path(self) -> Path:
        if self.client_secrets_env:
            return Path(self.client_secrets_env).expanduser()
        return self.home / "client_secret.json"

    @property
    def token_path(self) -> Path:
        return self.home / "token.json"

    @property
    def secrets_path(self) -> Path:
        """NAME=value lines that `set_env` may read without the value entering the chat."""
        return self.home / "secrets.env"

    @property
    def state_path(self) -> Path:
        return self.home / self.state_file

    @property
    def log_dir(self) -> Path:
        return self.home / "logs"

    @property
    def notebooks_dir(self) -> Path:
        return self.home / "notebooks"

    def ensure_dirs(self) -> None:
        for p in (self.home, self.log_dir, self.notebooks_dir):
            p.mkdir(parents=True, exist_ok=True)

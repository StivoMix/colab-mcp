"""Errors that explain *where* something failed and *how to fix it*.

Every failure surfaced to the MCP client goes through ColabMCPError so that the
agent (and the human reading over its shoulder) gets a message like:

    [runtime] Could not create a T4 GPU runtime: quota exhausted.
    How to fix: wait for your quota to refill, use accelerator="NONE", or upgrade to Colab Pro.

instead of a bare `false`.
"""

from __future__ import annotations

from enum import Enum


class Stage(str, Enum):
    CONFIG = "config"
    AUTH = "auth"
    API = "colab-api"
    RUNTIME = "runtime"
    KERNEL = "kernel"
    EXECUTION = "execution"
    NOTEBOOK = "notebook"
    FILES = "files"


class ColabMCPError(Exception):
    def __init__(
        self,
        stage: Stage,
        message: str,
        fix: str | None = None,
        details: str | None = None,
    ):
        super().__init__(message)
        self.stage = stage
        self.message = message
        self.fix = fix
        self.details = details

    def __str__(self) -> str:
        parts = [f"[{self.stage.value}] {self.message}"]
        if self.fix:
            parts.append(f"How to fix: {self.fix}")
        if self.details:
            parts.append(f"Details: {self.details}")
        return "\n".join(parts)


class AuthRequiredError(ColabMCPError):
    """No usable credentials are available and interactive login was not allowed."""


class RuntimeNotFoundError(ColabMCPError):
    """The runtime we were tracking no longer exists on Colab's side."""

"""Google sign-in for the Colab API.

Credential sources, in order:
  1. A cached login in <home>/token.json (refreshed automatically).
  2. An interactive browser login using your OAuth client in <home>/client_secret.json.
  3. Application Default Credentials (`gcloud auth application-default login --scopes=...`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from pathlib import Path

import anyio
import google.auth
import google.auth.exceptions
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials

from colab_mcp.config import Settings
from colab_mcp.errors import AuthRequiredError, ColabMCPError, Stage

log = logging.getLogger(__name__)

COLAB_SCOPE = "https://www.googleapis.com/auth/colaboratory"
SCOPES = [
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/userinfo.profile",
    COLAB_SCOPE,
]

SETUP_STEPS = (
    "One-time setup (about 3 minutes):\n"
    "  1. Open https://console.cloud.google.com/projectcreate and create (or pick) a project.\n"
    "  2. Enable the Colab API: https://console.cloud.google.com/apis/library/colaboratory.googleapis.com\n"
    "  3. Configure the OAuth consent screen (External, add yourself as a test user):\n"
    "     https://console.cloud.google.com/auth/overview\n"
    "  4. Create an OAuth client of type 'Desktop app': https://console.cloud.google.com/auth/clients\n"
    "     and download its JSON.\n"
    "  5. Save it as {secrets} (or point COLAB_MCP_CLIENT_SECRETS at it).\n"
    "  6. Run `colab-mcp login` in a terminal, or call the `login` tool."
)


def setup_steps(settings: Settings) -> str:
    return SETUP_STEPS.format(secrets=settings.client_secrets_path)


class AuthManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._creds: Credentials | google.auth.credentials.Credentials | None = None
        self._source: str | None = None
        self._lock = asyncio.Lock()
        self._refresh_lock = threading.Lock()
        self.email: str | None = None

    # ---------------------------------------------------------------- loading

    def _load_cached(self) -> Credentials | None:
        path = self.settings.token_path
        if not path.exists():
            return None
        try:
            creds = Credentials.from_authorized_user_file(str(path), SCOPES)
        except (ValueError, json.JSONDecodeError) as e:
            log.warning("ignoring unreadable token file %s: %s", path, e)
            return None
        self._source = f"cached login ({path})"
        return creds

    def _load_adc(self):
        try:
            creds, project = google.auth.default(scopes=SCOPES)
        except google.auth.exceptions.DefaultCredentialsError:
            return None
        self._source = "Application Default Credentials" + (
            f" (project {project})" if project else ""
        )
        return creds

    def _save(self, creds: Credentials) -> None:
        self.settings.ensure_dirs()
        self.settings.token_path.write_text(creds.to_json(), encoding="utf-8")

    def _refresh_blocking(self, creds) -> None:
        with self._refresh_lock:
            if creds.valid:
                return
            try:
                creds.refresh(Request())
            except google.auth.exceptions.RefreshError as e:
                raise ColabMCPError(
                    Stage.AUTH,
                    "Your saved Google login has expired or was revoked.",
                    fix="Call the `login` tool (or run `colab-mcp login`) to sign in again.",
                    details=str(e),
                ) from e
            except google.auth.exceptions.TransportError as e:
                raise ColabMCPError(
                    Stage.AUTH,
                    "Could not reach Google to refresh your login.",
                    fix="Check your internet connection / proxy and retry.",
                    details=str(e),
                ) from e
            if (
                isinstance(creds, Credentials)
                and self._source
                and "cached" in self._source
            ):
                self._save(creds)

    # ------------------------------------------------------------- interactive

    def _interactive_login_blocking(self, open_browser: bool) -> Credentials:
        from google_auth_oauthlib.flow import InstalledAppFlow

        secrets = self.settings.client_secrets_path
        if not secrets.exists():
            raise AuthRequiredError(
                Stage.AUTH,
                f"No OAuth client file found at {secrets}, so I can't sign you in.",
                fix=setup_steps(self.settings),
            )
        try:
            flow = InstalledAppFlow.from_client_secrets_file(str(secrets), SCOPES)
        except (ValueError, json.JSONDecodeError) as e:
            raise ColabMCPError(
                Stage.CONFIG,
                f"{secrets} is not a valid OAuth client file.",
                fix="Download the JSON of an OAuth client of type 'Desktop app' (not 'Web application') "
                "from https://console.cloud.google.com/auth/clients and save it there.",
                details=str(e),
            ) from e

        try:
            creds = flow.run_local_server(
                host="localhost",
                port=0,
                open_browser=open_browser,
                timeout_seconds=self.settings.login_timeout,
                authorization_prompt_message="Sign in to Google for colab-mcp: {url}",
                success_message="colab-mcp is signed in. You can close this tab.",
            )
        except AttributeError as e:
            # google-auth-oauthlib raises AttributeError when the local server times out
            raise ColabMCPError(
                Stage.AUTH,
                f"Sign-in was not completed within {self.settings.login_timeout}s.",
                fix="Call `login` again and finish the Google sign-in in the browser tab that opens.",
            ) from e
        except Exception as e:  # oauthlib raises a zoo of error types
            msg = str(e)
            fix = (
                "Retry `login`. If it keeps failing, re-check the setup steps:\n"
                + setup_steps(self.settings)
            )
            if "access_denied" in msg:
                fix = (
                    "You (or Google) denied access. If the consent screen is in 'Testing', add your "
                    "Google account as a test user at https://console.cloud.google.com/auth/audience."
                )
            raise ColabMCPError(
                Stage.AUTH, "Google sign-in failed.", fix=fix, details=msg
            ) from e

        self._save(creds)
        self._source = f"cached login ({self.settings.token_path})"
        return creds

    # ------------------------------------------------------------------ public

    async def login(self, open_browser: bool = True) -> str:
        """Force a fresh interactive login. Returns a description of the account."""
        async with self._lock:
            creds = await anyio.to_thread.run_sync(
                self._interactive_login_blocking, open_browser, abandon_on_cancel=True
            )
            self._creds = creds
            self.email = None
        return await self.describe_account()

    async def get_credentials(self, interactive: bool = True):
        async with self._lock:
            if self._creds is None:
                self._creds = self._load_cached() or self._load_adc()
            if self._creds is None:
                if not interactive:
                    raise AuthRequiredError(
                        Stage.AUTH,
                        "You are not signed in to Google.",
                        fix="Call the `login` tool (or run `colab-mcp login`).\n"
                        + setup_steps(self.settings),
                    )
                self._creds = await anyio.to_thread.run_sync(
                    self._interactive_login_blocking, True, abandon_on_cancel=True
                )
            creds = self._creds
        if not creds.valid:
            await anyio.to_thread.run_sync(self._refresh_blocking, creds)
        return creds

    async def access_token(self, interactive: bool = True) -> str:
        creds = await self.get_credentials(interactive=interactive)
        return creds.token

    async def invalidate(self) -> None:
        """Called after a 401: force a refresh next time."""
        async with self._lock:
            if self._creds is not None and hasattr(self._creds, "expiry"):
                self._creds.token = None

    def logout(self) -> bool:
        self._creds = None
        self.email = None
        path: Path = self.settings.token_path
        if path.exists():
            path.unlink()
            return True
        return False

    @property
    def source(self) -> str | None:
        return self._source

    def has_any_credentials(self) -> bool:
        if self._creds is not None or self.settings.token_path.exists():
            return True
        try:
            google.auth.default(scopes=SCOPES)
            return True
        except google.auth.exceptions.DefaultCredentialsError:
            return False

    async def describe_account(self) -> str:
        if self.email is None:
            import httpx

            token = await self.access_token(interactive=False)
            try:
                async with httpx.AsyncClient(timeout=15) as c:
                    r = await c.get(
                        "https://openidconnect.googleapis.com/v1/userinfo",
                        headers={"Authorization": f"Bearer {token}"},
                    )
                if r.status_code == 200:
                    self.email = r.json().get("email") or "unknown account"
                else:
                    self.email = "unknown account"
            except httpx.HTTPError:
                self.email = "unknown account"
        return f"{self.email} via {self._source}"

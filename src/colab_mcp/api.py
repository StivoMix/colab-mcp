"""Client for the public Colab API (colaboratory.googleapis.com).

This is the same API the official Colab VS Code extension uses to create runtimes
headlessly: no browser tab and no "Connect" button.

    GET    /v1beta/runtimespecs              -> which machines you're eligible for
    POST   /v1beta/runtimes?requestId=...    -> long-running operation creating a runtime
    GET    /v1/operations/{id}:wait          -> wait for that operation
    GET    /v1beta/runtimes[/{id}]           -> runtime(s) incl. fresh connectionInfo token
    DELETE /v1beta/runtimes/{id}             -> release the machine
    GET    /v1beta/subscription              -> Free / Pro / Pro+
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import uuid
from dataclasses import dataclass
from typing import Any

import httpx

from colab_mcp.auth import AuthManager
from colab_mcp.config import Settings
from colab_mcp.errors import ColabMCPError, RuntimeNotFoundError, Stage

log = logging.getLogger(__name__)

CLIENT_AGENT_HEADER = "X-Colab-Client-Agent"
CLIENT_AGENT = "colab-mcp"
WAIT_OPERATION_TIMEOUT = "200s"  # server-side create deadline is 180s
FAILED_PRECONDITION = 9
QUOTA_FAQ = "https://research.google.com/colaboratory/faq.html#resource-limits"


def norm_accel(name: str | None) -> str:
    """'v5e-1' -> 'V5E1', 'cpu' / '' / None -> 'NONE'."""
    if not name:
        return "NONE"
    n = re.sub(r"[^A-Z0-9]", "", name.upper())
    return "NONE" if n in ("", "CPU", "NONE", "DEFAULT") else n


@dataclass
class RuntimeSpec:
    variant: str  # VARIANT_CPU / VARIANT_GPU / VARIANT_TPU
    accelerator: str  # NONE / T4 / L4 / A100 / ...
    shape: str  # SHAPE_STANDARD / SHAPE_HIGHMEM
    eligible: bool = True

    @property
    def key(self) -> dict[str, str]:
        return {
            "variant": self.variant,
            "accelerator": self.accelerator,
            "shape": self.shape,
        }

    @property
    def high_ram(self) -> bool:
        return self.shape == "SHAPE_HIGHMEM"

    def label(self) -> str:
        acc = "CPU" if norm_accel(self.accelerator) == "NONE" else self.accelerator
        return f"{acc}{' (High-RAM)' if self.high_ram else ''}"

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "RuntimeSpec":
        key = d.get("key", d)
        return cls(
            variant=key.get("variant", "VARIANT_UNSPECIFIED"),
            accelerator=key.get("accelerator", "NONE"),
            shape=key.get("shape", "SHAPE_STANDARD"),
            eligible=bool(d.get("eligible", True)),
        )


@dataclass
class ConnectionInfo:
    url: str
    token: str
    endpoint: str | None
    expire_time: dt.datetime | None

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "ConnectionInfo":
        exp = d.get("expireTime")
        expire_time = None
        if exp:
            try:
                expire_time = dt.datetime.fromisoformat(exp.replace("Z", "+00:00"))
            except ValueError:
                expire_time = None
        return cls(
            url=d["url"].rstrip("/"),
            token=d["token"],
            endpoint=d.get("endpoint"),
            expire_time=expire_time,
        )


@dataclass
class Runtime:
    name: str  # "runtimes/<id>"
    spec: RuntimeSpec | None
    connection: ConnectionInfo | None

    @property
    def id(self) -> str:
        return self.name.split("/", 1)[-1]

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Runtime":
        spec = d.get("runtimeSpec")
        conn = d.get("connectionInfo")
        return cls(
            name=d["name"],
            spec=RuntimeSpec.from_json(spec) if spec else None,
            connection=ConnectionInfo.from_json(conn)
            if conn and conn.get("url")
            else None,
        )


def _error_info(
    details: list[dict[str, Any]] | None,
) -> tuple[str | None, dict[str, Any]]:
    for d in details or []:
        if d.get("@type", "").endswith("google.rpc.ErrorInfo"):
            return d.get("reason"), d.get("metadata") or {}
    return None, {}


def explain_google_error(
    status_code: int | None,
    error: dict[str, Any],
    *,
    action: str,
    requested_accelerator: str | None = None,
) -> ColabMCPError:
    """Turn a google.rpc.Status-shaped error into something a human can act on."""
    code = error.get("code", status_code)
    message = error.get("message") or "no message"
    status = error.get("status", "")
    reason, meta = _error_info(error.get("details"))
    details = f"HTTP {status_code} {status} {reason or ''}: {message}".replace(
        "  ", " "
    )

    def err(
        msg: str, fix: str | None = None, stage: Stage = Stage.API
    ) -> ColabMCPError:
        return ColabMCPError(stage, f"{action} failed: {msg}", fix=fix, details=details)

    if reason == "SERVICE_DISABLED" or "has not been used in project" in message:
        url = meta.get("activationUrl") or (
            "https://console.cloud.google.com/apis/library/colaboratory.googleapis.com"
        )
        return err(
            "the Colab API is not enabled in the Google Cloud project your OAuth client belongs to.",
            f"Enable it at {url} , wait ~1 minute, then retry.",
        )
    if reason == "ACCESS_TOKEN_SCOPE_INSUFFICIENT":
        return err(
            "your login doesn't include the Colab permission.",
            "Call `logout` then `login` again and tick every permission on the consent screen. "
            "If you use gcloud ADC, re-run it with --scopes including "
            "https://www.googleapis.com/auth/colaboratory.",
            Stage.AUTH,
        )
    if reason == "OAUTH_CONSENT_REQUIRED":
        return err(
            "Google wants you to re-approve access.",
            "Call `logout` then `login` again."
            + (
                f" Or open {meta['unauthorized_redirect_uri']}"
                if meta.get("unauthorized_redirect_uri")
                else ""
            ),
            Stage.AUTH,
        )
    if reason == "TOO_MANY_ACTIVE_RUNTIMES" or (status_code == 412):
        return err(
            "you already have the maximum number of active Colab runtimes.",
            "Call `list_runtimes` and `stop_runtime` on one you don't need, or close runtimes at "
            "https://colab.research.google.com (Runtime > Manage sessions).",
            Stage.RUNTIME,
        )
    if reason == "DENYLISTED":
        return err(
            "Colab has blocked this account from getting runtimes (usually due to a terms-of-service "
            "or abuse flag).",
            "Try a different Google account; see https://research.google.com/colaboratory/faq.html.",
            Stage.RUNTIME,
        )
    if reason in ("QUOTA_EXCEEDED_USAGE_TIME", "QUOTA_DENIED_REQUESTED_VARIANTS") or (
        code == 429 or status == "RESOURCE_EXHAUSTED"
    ):
        return err(
            "you've hit your Colab usage limit for this kind of machine.",
            f"Use a CPU runtime (accelerator='NONE'), wait for your quota to refill, or upgrade. {QUOTA_FAQ}",
            Stage.RUNTIME,
        )
    if (
        requested_accelerator
        and requested_accelerator != "NONE"
        and code == FAILED_PRECONDITION
    ):
        return err(
            f"no {requested_accelerator} machines are available right now.",
            "Try another accelerator (see `list_runtime_types`) or try again in a few minutes.",
            Stage.RUNTIME,
        )
    if status_code == 401 or code == 16 or status == "UNAUTHENTICATED":
        return err(
            "Google rejected your login.",
            "Call `logout` then `login` to sign in again.",
            Stage.AUTH,
        )
    if status_code == 403 or status == "PERMISSION_DENIED":
        return err(
            "permission denied.",
            "Make sure the Colab API is enabled in your OAuth client's project, the consent screen lists "
            "your account as a test user, and you approved the Colab permission at login.",
            Stage.AUTH,
        )
    if status_code == 404 or status == "NOT_FOUND":
        return RuntimeNotFoundError(
            Stage.RUNTIME,
            f"{action} failed: it no longer exists (Colab probably reclaimed it after inactivity).",
            fix="Call `start_runtime` to get a fresh runtime.",
            details=details,
        )
    if status_code and status_code >= 500:
        return err(
            "Colab's servers returned an internal error.",
            "This is usually temporary - retry in a minute.",
        )
    return err(message)


class ColabApi:
    def __init__(
        self,
        settings: Settings,
        auth: AuthManager,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.settings = settings
        self.auth = auth
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, read=240.0),
            transport=transport,
            headers={CLIENT_AGENT_HEADER: CLIENT_AGENT, "Accept": "application/json"},
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _request(
        self,
        method: str,
        url: str,
        *,
        action: str,
        params: dict[str, Any] | None = None,
        json: Any = None,
        requested_accelerator: str | None = None,
        interactive_auth: bool = True,
    ) -> dict[str, Any]:
        for attempt in (1, 2):
            creds = await self.auth.get_credentials(interactive=interactive_auth)
            headers = {"Authorization": f"Bearer {creds.token}"}
            quota_project = getattr(creds, "quota_project_id", None)
            if quota_project:
                headers["x-goog-user-project"] = quota_project
            try:
                resp = await self._client.request(
                    method, url, params=params, json=json, headers=headers
                )
            except httpx.TimeoutException as e:
                raise ColabMCPError(
                    Stage.API,
                    f"{action} timed out talking to {httpx.URL(url).host}.",
                    fix="Check your connection and retry.",
                    details=repr(e),
                ) from e
            except httpx.HTTPError as e:
                raise ColabMCPError(
                    Stage.API,
                    f"{action} failed: couldn't reach {httpx.URL(url).host}.",
                    fix="Check your internet connection, VPN or proxy settings and retry.",
                    details=repr(e),
                ) from e
            log.info("%s %s -> %s", method, url, resp.status_code)
            if resp.status_code == 401 and attempt == 1:
                await self.auth.invalidate()
                continue
            break

        text = resp.text
        if text.startswith(")]}'"):
            text = text.split("\n", 1)[1] if "\n" in text else ""
        body: dict[str, Any] = {}
        if text.strip():
            try:
                body = httpx.Response(200, content=text).json()
            except ValueError:
                body = {"_raw": text[:500]}
        if resp.is_success:
            return body
        error = (
            body.get("error")
            if isinstance(body.get("error"), dict)
            else {"message": body.get("_raw") or resp.reason_phrase}
        )
        raise explain_google_error(
            resp.status_code,
            error,
            action=action,
            requested_accelerator=requested_accelerator,
        )

    def _api(self, path: str) -> str:
        return f"{self.settings.colab_api}/{path.lstrip('/')}"

    # ------------------------------------------------------------- endpoints

    async def list_runtime_specs(self) -> list[RuntimeSpec]:
        body = await self._request(
            "GET", self._api("v1beta/runtimespecs"), action="Listing runtime types"
        )
        return [RuntimeSpec.from_json(s) for s in body.get("runtimeSpecs", [])]

    async def list_runtimes(self) -> list[Runtime]:
        body = await self._request(
            "GET", self._api("v1beta/runtimes"), action="Listing runtimes"
        )
        return [Runtime.from_json(r) for r in body.get("runtimes", [])]

    async def get_runtime(self, runtime_id: str) -> Runtime:
        rid = runtime_id.split("/", 1)[-1]
        body = await self._request(
            "GET", self._api(f"v1beta/runtimes/{rid}"), action=f"Fetching runtime {rid}"
        )
        return Runtime.from_json(body)

    async def delete_runtime(self, runtime_id: str) -> None:
        rid = runtime_id.split("/", 1)[-1]
        await self._request(
            "DELETE",
            self._api(f"v1beta/runtimes/{rid}"),
            params={"allowMissing": "true"},
            action=f"Stopping runtime {rid}",
        )

    async def get_subscription(self) -> dict[str, Any]:
        return await self._request(
            "GET", self._api("v1beta/subscription"), action="Fetching subscription"
        )

    async def get_usage_info(self) -> dict[str, Any]:
        """Compute-unit balance & eligible accelerators (same endpoint the VS Code extension uses)."""
        return await self._request(
            "GET",
            f"{self.settings.colab_gapi}/v1/user-info",
            params={"get_ccu_consumption_info": "true"},
            action="Fetching compute-unit usage",
        )

    async def create_runtime(self, spec: RuntimeSpec) -> Runtime:
        accel = norm_accel(spec.accelerator)
        action = f"Creating a {spec.label()} runtime"
        op = await self._request(
            "POST",
            self._api("v1beta/runtimes"),
            params={"requestId": str(uuid.uuid4())},
            json={"runtimeSpec": spec.key},
            action=action,
            requested_accelerator=accel,
        )
        # Wait for the long-running operation.
        while not op.get("done"):
            op_name = op.get("name", "")
            if not op_name:
                raise ColabMCPError(
                    Stage.API,
                    f"{action} failed: Colab returned an unexpected response (no operation name).",
                    details=str(op)[:500],
                )
            op_id = op_name.split("operations/", 1)[-1]
            op = await self._request(
                "GET",
                self._api(f"v1/operations/{op_id}:wait"),
                params={"timeout": WAIT_OPERATION_TIMEOUT},
                action=action,
                requested_accelerator=accel,
            )
        if op.get("error"):
            raise explain_google_error(
                None, op["error"], action=action, requested_accelerator=accel
            )
        response = op.get("response") or {}
        if response.get("name") and response.get("connectionInfo"):
            return Runtime.from_json(response)
        name = response.get("name") or (op.get("metadata") or {}).get("target")
        if not name:
            raise ColabMCPError(
                Stage.API,
                f"{action}: the operation finished but didn't say which runtime it created.",
                fix="Call `list_runtimes` - the runtime may exist anyway.",
                details=str(op)[:500],
            )
        return await self.get_runtime(name)

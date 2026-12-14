"""Request guard: a Host allowlist (against DNS rebinding) and a same-site check on every state change.

VidNotes has no login (SPEC §2), so this is what stops another web page open in the same browser from
deleting jobs or changing settings by posting to `127.0.0.1:8800`, and stops a rebinding page from
reading the library under a foreign host name.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from collections.abc import Iterable
from urllib.parse import urlsplit

from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_CGNAT = ipaddress.ip_network("100.64.0.0/10")  # Tailscale and similar


def default_allowed_hosts(environ: dict[str, str] | None = None) -> set[str]:
    """Loopback names, this computer's name (plain and `.local`), and `VIDNOTES_ALLOWED_HOSTS`."""
    env = os.environ if environ is None else environ
    hosts = {"localhost"}
    name = socket.gethostname().lower().strip(".")
    if name:
        short = name.split(".")[0]
        hosts |= {name, short, f"{short}.local"}
    hosts |= {h.strip().lower() for h in env.get("VIDNOTES_ALLOWED_HOSTS", "").split(",") if h.strip()}
    return hosts


def host_name(host: str) -> str:
    """The name part of a Host header: no port, no IPv6 brackets, lower case."""
    host = host.strip().lower()
    if host.startswith("["):
        return host[1 : host.find("]")] if "]" in host else host[1:]
    if host.count(":") == 1:
        return host.split(":", 1)[0]
    return host


def host_allowed(host: str, allowed: Iterable[str]) -> bool:
    name = host_name(host)
    if not name:
        return False
    if name in allowed:
        return True
    try:
        ip = ipaddress.ip_address(name)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local or (ip.version == 4 and ip in _CGNAT)


def same_site(headers: dict[str, str]) -> bool:
    """True unless the browser says the request came from another site.

    Uses Fetch Metadata when the browser sends it, else Origin, else Referer. A request with none of
    them (curl, the CLI, tests) is allowed: those can't be forged by a web page.
    """
    host = headers.get("host", "").strip().lower()
    site = headers.get("sec-fetch-site")
    if site is not None:
        return site.strip().lower() in ("same-origin", "none")
    origin = headers.get("origin")
    if origin is not None:
        return origin.strip().lower() != "null" and urlsplit(origin.strip()).netloc.lower() == host
    referer = headers.get("referer")
    if referer:
        return urlsplit(referer.strip()).netloc.lower() == host
    return True


# Pages can't be framed, and a note can't load an image from another site (which would leak the
# reader's address).
SECURITY_HEADERS = (
    (b"x-frame-options", b"DENY"),
    (b"content-security-policy", b"frame-ancestors 'none'; img-src 'self' data:"),
)


class GuardMiddleware:
    def __init__(self, app: ASGIApp, allowed_hosts: Iterable[str] | None = None) -> None:
        self.app = app
        self.allowed = {h.lower() for h in (allowed_hosts if allowed_hosts is not None else default_allowed_hosts())}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        inner_send = send

        async def send(message):
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", []), *SECURITY_HEADERS]
            await inner_send(message)

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        if not host_allowed(headers.get("host", ""), self.allowed):
            response = PlainTextResponse(
                "Unknown host name. Add it to VIDNOTES_ALLOWED_HOSTS to use VidNotes under this name.", 400
            )
        elif scope["method"] not in SAFE_METHODS and not same_site(headers):
            response = PlainTextResponse("Cross-site request refused.", 403)
        else:
            await self.app(scope, receive, send)
            return
        await response(scope, receive, send)

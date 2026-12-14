"""In-process network guard for offline-only runs.

``install_network_guard()`` registers a PEP 578 audit hook that refuses every
outbound DNS lookup / IP connect / sendto (AF_UNIX stays allowed) by raising
``ConnectionRefusedError`` (an ``OSError``). That is exactly what a host without
network produces, so library fallbacks behave as offline (e.g. ``torch.hub``
turns the ``URLError`` into "use the local cache"). Audit hooks cannot be
removed, so the guard holds for the rest of the process.

Unprivileged network namespaces (``unshare -rn``) are not permitted on
server-cp05, hence the in-process guard.
"""

from __future__ import annotations

import socket
import sys
from typing import Any

_BLOCKED_EVENTS = frozenset(
    {
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.gethostbyname_ex",
        "socket.gethostbyaddr",
        "socket.connect",
        "socket.sendto",
        "socket.sendmsg",
    }
)

_attempts: list[str] = []
_installed = False


def _is_unix_socket(args: tuple[Any, ...]) -> bool:
    sock = args[0] if args else None
    return isinstance(sock, socket.socket) and sock.family == getattr(socket, "AF_UNIX", -1)


def _hook(event: str, args: tuple[Any, ...]) -> None:
    if event not in _BLOCKED_EVENTS:
        return
    if event in ("socket.connect", "socket.sendto", "socket.sendmsg") and _is_unix_socket(args):
        return
    target = args[1] if event.startswith("socket.connect") and len(args) > 1 else (args[0] if args else None)
    _attempts.append(f"{event}:{target!r}"[:200])
    raise ConnectionRefusedError(f"roadobs offline guard: network disabled ({event})")


def install_network_guard() -> None:
    global _installed
    if not _installed:
        sys.addaudithook(_hook)
        _installed = True


def blocked_attempts() -> list[str]:
    return list(_attempts)

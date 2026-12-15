"""WebSocket connection manager for real-time song preparation updates and DMs."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional

from fastapi import WebSocket

logger = logging.getLogger("vozativa.ws")


class ConnectionManager:
    """Thread-safe WebSocket manager supporting user-specific and broadcast channels."""

    def __init__(self) -> None:
        self.user_sockets: dict[int, set[WebSocket]] = {}
        self.job_sockets: set[WebSocket] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect_user(self, user_id: int, ws: WebSocket) -> None:
        await ws.accept()
        self.user_sockets.setdefault(user_id, set()).add(ws)

    def disconnect_user(self, user_id: int, ws: WebSocket) -> None:
        conns = self.user_sockets.get(user_id)
        if conns and ws in conns:
            conns.discard(ws)

    async def connect_jobs(self, ws: WebSocket) -> None:
        await ws.accept()
        self.job_sockets.add(ws)

    def disconnect_jobs(self, ws: WebSocket) -> None:
        self.job_sockets.discard(ws)

    async def send_to_user(self, user_id: int, payload: dict[str, Any]) -> None:
        conns = list(self.user_sockets.get(user_id, ()))
        if not conns:
            return
        data = json.dumps(payload, ensure_ascii=False)
        dead: list[WebSocket] = []
        for ws in conns:
            try:
                await ws.send_text(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect_user(user_id, ws)

    async def broadcast_job(self, payload: dict[str, Any]) -> None:
        if not self.job_sockets:
            return
        data = json.dumps(payload, ensure_ascii=False)
        dead: list[WebSocket] = []
        for ws in list(self.job_sockets):
            try:
                await ws.send_text(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect_jobs(ws)

    def broadcast_job_sync(self, payload: dict[str, Any]) -> None:
        """Schedule a job progress broadcast from a worker thread."""
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast_job(payload), self._loop)

    def send_to_user_sync(self, user_id: int, payload: dict[str, Any]) -> None:
        """Schedule a user notification from a sync endpoint/thread."""
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self.send_to_user(user_id, payload), self._loop)


ws_manager = ConnectionManager()

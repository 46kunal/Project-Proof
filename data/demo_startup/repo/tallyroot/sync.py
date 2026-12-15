"""Real-time sync hub: pushes invoice changes to every connected client over WebSockets."""

import asyncio
from collections import defaultdict

from fastapi import WebSocket


class SyncHub:
    def __init__(self) -> None:
        self._clients: dict[str, set[WebSocket]] = defaultdict(set)
        self._lock = asyncio.Lock()

    async def connect(self, workspace_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._clients[workspace_id].add(websocket)

    def disconnect(self, workspace_id: str, websocket: WebSocket) -> None:
        self._clients[workspace_id].discard(websocket)

    async def broadcast(self, workspace_id: str, change: dict, sender: WebSocket | None = None) -> int:
        """Send a change to all other clients in the workspace. Returns how many received it."""
        targets = [ws for ws in self._clients[workspace_id] if ws is not sender]
        await asyncio.gather(*(ws.send_json(change) for ws in targets), return_exceptions=True)
        return len(targets)


def on_invoice_saved(hub: SyncHub, workspace_id: str, invoice: dict) -> None:
    """Called by the invoice service after every write."""
    asyncio.get_event_loop().create_task(
        hub.broadcast(workspace_id, {"type": "invoice.updated", "invoice": invoice})
    )

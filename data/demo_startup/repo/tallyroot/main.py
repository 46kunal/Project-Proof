"""HTTP entry point."""

from fastapi import FastAPI, WebSocket

from tallyroot.billing.invoices import router as invoices_router
from tallyroot.security import enforce_https
from tallyroot.sync import SyncHub

app = FastAPI(title="Tallyroot")
app.middleware("http")(enforce_https)
app.include_router(invoices_router, prefix="/invoices")

hub = SyncHub()


@app.websocket("/ws/sync/{workspace_id}")
async def sync_socket(websocket: WebSocket, workspace_id: str):
    """Real-time sync: every client in a workspace receives invoice changes as they happen."""
    await hub.connect(workspace_id, websocket)
    try:
        while True:
            change = await websocket.receive_json()
            await hub.broadcast(workspace_id, change, sender=websocket)
    finally:
        hub.disconnect(workspace_id, websocket)

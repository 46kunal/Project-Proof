import asyncio

from tallyroot.sync import SyncHub


class FakeSocket:
    def __init__(self):
        self.sent = []

    async def accept(self):
        pass

    async def send_json(self, data):
        self.sent.append(data)


def test_broadcast_reaches_other_clients():
    hub = SyncHub()
    a, b = FakeSocket(), FakeSocket()
    asyncio.run(hub.connect("w1", a))
    asyncio.run(hub.connect("w1", b))
    assert asyncio.run(hub.broadcast("w1", {"x": 1}, sender=a)) == 1
    assert b.sent == [{"x": 1}]

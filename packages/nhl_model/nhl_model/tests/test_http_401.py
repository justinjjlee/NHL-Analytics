import requests
import types

from packages.nhl_model.nhl_model.src import boxscore


class DummyResp:
    def __init__(self, status_code=401):
        self.status_code = status_code

    def raise_for_status(self):
        raise requests.HTTPError("401 Client Error: Unauthorized")

    def json(self):
        return {}


class DummySession:
    def get(self, *args, **kwargs):
        return DummyResp()


def test_fetch_boxscore_handles_401(monkeypatch):
    # Replace get_session to return a dummy session that returns 401
    monkeypatch.setattr(boxscore, 'get_session', lambda: DummySession())
    res = boxscore.fetch_boxscore(12345, use_cache=False)
    assert res is None, "fetch_boxscore should return None on 401 rather than raise"

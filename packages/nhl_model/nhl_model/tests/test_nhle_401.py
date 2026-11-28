from packages.nhl_model.nhl_model.src import nhl_api


def test_fetch_schedule_nhle_handles_401(monkeypatch):
    class DummyResp:
        status_code = 401

        def raise_for_status(self):
            raise Exception('401')

        def json(self):
            return {}

    class DummySession:
        def get(self, *a, **k):
            return DummyResp()

    # monkeypatch get_session to return DummySession
    # nhl_api did `from .http import get_session`, so patch the name where it is looked up
    monkeypatch.setattr(nhl_api, 'get_session', lambda *a, **k: DummySession())
    res = nhl_api.fetch_schedule_nhle('2025-12-01', '2025-12-15')
    assert res is None

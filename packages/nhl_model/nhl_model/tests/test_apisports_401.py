from packages.nhl_model.nhl_model.src import boxscore


def test_fetch_boxscore_uses_apisports_and_handles_401(monkeypatch):
    # Simulate api-sports returning None (e.g., due to 401), and ESPN also returning None via monkeypatch
    monkeypatch.setattr('packages.nhl_model.nhl_model.src.apisports.fetch_boxscore_from_api_sports', lambda params: None)

    class DummyResp:
        status_code = 401

        def raise_for_status(self):
            raise Exception('401')

        def json(self):
            return {}

    class DummySession:
        def get(self, *a, **k):
            return DummyResp()

    monkeypatch.setattr(boxscore, 'get_session', lambda: DummySession())
    res = boxscore.fetch_boxscore(12345678, use_cache=False)
    assert res is None

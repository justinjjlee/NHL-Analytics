from unittest.mock import patch

from src.boxscore import fetch_boxscore


def test_fetch_boxscore_uses_nhl_stats(monkeypatch):
    sample = {"gameId": 2023020204, "some": "value"}
    monkeypatch.setattr('src.boxscore.fetch_boxscore_from_api_sports', lambda params: None)
    monkeypatch.setattr('src.nhl_stats.fetch_game_nhl_stats', lambda game_id: sample)
    res = fetch_boxscore(2023020204, use_cache=False)
    assert isinstance(res, dict)
    assert res.get('gameId') == 2023020204

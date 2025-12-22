import pytest
from unittest.mock import patch, Mock

from packages.nhl_model.nhl_model.src import nhl_stats


def test_fetch_game_nhl_stats_401(monkeypatch):
    mock_s = Mock()
    mock_r = Mock()
    mock_r.status_code = 401
    mock_s.get.return_value = mock_r
    monkeypatch.setattr(nhl_stats, 'get_session', lambda: mock_s)
    assert nhl_stats.fetch_game_nhl_stats(12345) is None


def test_fetch_schedule_nhl_stats_404(monkeypatch):
    mock_s = Mock()
    mock_r = Mock()
    mock_r.status_code = 404
    mock_s.get.return_value = mock_r
    monkeypatch.setattr(nhl_stats, 'get_session', lambda: mock_s)
    assert nhl_stats.fetch_schedule_nhl_stats('2025-12-01', '2025-12-02') is None

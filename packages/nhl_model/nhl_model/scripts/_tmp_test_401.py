import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src import boxscore


class DummyResp:
    status_code = 401

    def raise_for_status(self):
        raise Exception("401")

    def json(self):
        return {}


class DummySession:
    def get(self, *a, **k):
        return DummyResp()


boxscore.get_session = lambda: DummySession()
res = boxscore.fetch_boxscore(999999, use_cache=False)
print("fetch_boxscore returned:", res)

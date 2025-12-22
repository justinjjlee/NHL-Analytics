import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def get_session(retries: int = 3, backoff_factor: float = 0.3) -> requests.Session:
    """Create a requests.Session configured with sensible retries and default headers.

    This helps avoid lightweight blocks from remote hosts and provides a central place
    to tweak headers (User-Agent/Referer) when we encounter 401-like problems.
    """
    session = requests.Session()
    # Default headers that mimic a modern browser
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/119.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/javascript, */*; q=0.01",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        # Some endpoints are sensitive to a referer header
        "Referer": "https://www.espn.com/",
    })

    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "POST"),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session

import socket
import requests

# Override socket to use Google's DNS
original_getaddrinfo = socket.getaddrinfo

def custom_getaddrinfo(host, port, *args, **kwargs):
    """Use Google DNS for resolution"""
    try:
        # Try original first
        return original_getaddrinfo(host, port, *args, **kwargs)
    except socket.gaierror:
        # Fall back to Google DNS
        if host == 'statsapi.web.nhl.com':
            # statsapi.web.nhl.com resolves to this IP (you may need to look up the current IP)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('23.79.231.26', port))]
        raise

socket.getaddrinfo = custom_getaddrinfo

# Test
url = 'https://statsapi.web.nhl.com/api/v1/schedule'
params = {'startDate': '2025-12-22', 'endDate': '2025-12-22'}

try:
    resp = requests.get(url, params=params, timeout=10)
    print(f'Status: {resp.status_code}')
    data = resp.json()
    games = sum(len(d.get('games', [])) for d in data.get('dates', []))
    print(f'Games: {games}')
except Exception as e:
    print(f'Error: {e}')

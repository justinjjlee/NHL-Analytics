import requests

# Test various NHLE API endpoints
endpoints = [
    'https://api-web.nhle.com/v1/schedule?date=2025-12-22',
    'https://api-web.nhle.com/v1/schedule/2025-12-22',
]

for url in endpoints:
    print(f"\nTesting: {url}")
    try:
        resp = requests.get(url, timeout=10)
        print(f'  Status: {resp.status_code}')
        if resp.status_code == 200:
            data = resp.json()
            print(f'  ✅ Success!')
            print(f'  Type: {type(data).__name__}')
            if isinstance(data, dict):
                print(f'  Keys: {list(data.keys())[:5]}')
            elif isinstance(data, list):
                print(f'  Items: {len(data)}')
                if len(data) > 0:
                    print(f'  First item keys: {list(data[0].keys())[:5] if isinstance(data[0], dict) else "..."}')
    except Exception as e:
        print(f'  ❌ Error: {type(e).__name__}')

import os
import urllib.request
import urllib.parse
import json

def test_live_models():
    password = os.getenv('ADMIN_PASSWORD', 'password')
    data = urllib.parse.urlencode({'username': 'admin', 'password': password}).encode()
    req = urllib.request.Request(
        'http://localhost:8000/api/v1/auth/login',
        data=data,
        headers={'Content-Type': 'application/x-www-form-urlencoded'}
    )
    resp = json.loads(urllib.request.urlopen(req).read())
    token = resp['access_token']

    req2 = urllib.request.Request(
        'http://localhost:8000/api/v1/models',
        headers={'Authorization': f'Bearer {token}'}
    )
    models = json.loads(urllib.request.urlopen(req2).read())

    print(f"Total models returned by live API: {len(models)}")
    for m in models:
        avail_str = "AVAILABLE" if m['available'] else "UNAVAILABLE"
        print(f"  {m['id']:<20} | {m['name']:<35} | {avail_str} | type: {m['model_type']}")

if __name__ == '__main__':
    test_live_models()

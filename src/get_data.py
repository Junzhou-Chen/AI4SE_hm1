# fetch_repos.py
import os, requests

os.makedirs("data/raw", exist_ok=True)
token = 'token'  # 从环境变量读取 token
if not token:
    raise RuntimeError("❌ Please set GITHUB_TOKEN first!")

headers = {
    "Accept": "application/vnd.github+json",
    "Authorization": f"Bearer {token}",
}

query = "language:python stars:>50 license:mit,apache-2.0,bsd-3-clause fork:false archived:false"
url = "https://api.github.com/search/repositories"
params = {"q": query, "per_page": 100}

print("🔍 Fetching repositories from GitHub...")
r = requests.get(url, headers=headers, params=params)
r.raise_for_status()
data = r.json()

out_path = "data/raw/raw_repos.txt"
with open(out_path, "w") as f:
    for item in data.get("items", []):
        f.write(item["full_name"] + "\n")

print(f"✅ Saved {len(data.get('items', []))} repos to {out_path}")

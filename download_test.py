import requests

pdb_id = "1LYZ"

url = f"https://files.rcsb.org/download/{pdb_id}.pdb"

response = requests.get(url)
response.raise_for_status()

with open(f"{pdb_id}.pdb", "w") as f:
    f.write(response.text)

print("Downloaded:", pdb_id)
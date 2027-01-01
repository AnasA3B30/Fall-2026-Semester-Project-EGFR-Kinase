import time
import pandas as pd
from chembl_webresource_client.settings import Settings

'''
Used to retrieve and download dataset from global repositories used in real world BioChem research
'''

# ChEMBL's client defaults to 20 rows per request and reads this setting when
# the client is imported, so it must be set BEFORE importing new_client.

Settings.Instance().MAX_LIMIT = 1000

from chembl_webresource_client.new_client import new_client

print("Libraries ready...", flush=True)

activities = new_client.activity

query = activities.filter(
    target_chembl_id="CHEMBL203",
    standard_type="IC50"
).only([
    "molecule_chembl_id",
    "canonical_smiles",
    "standard_type",
    "standard_value",
    "standard_units",
    "standard_relation",
    "assay_chembl_id"
])

print("Fetching records...", flush=True)

results = []
batch_size = 1000
offset = 0
max_attempts = 5

while True:
    batch = None
    for attempt in range(1, max_attempts + 1):
        try:
            batch = list(query[offset:offset + batch_size])
            break
        except Exception as e:
            # EBI's ChEMBL API occasionally returns 500/504; retry the page.
            print(f"Request failed at offset {offset} (attempt {attempt}/{max_attempts}): "
                  f"{type(e).__name__}: {str(e)[:100]}", flush=True)
            time.sleep(5 * attempt)

    if batch is None:
        raise RuntimeError(f"Could not fetch records at offset {offset} after {max_attempts} attempts")

    if not batch:
        break

    results.extend(batch)
    offset += len(batch)
    print(f"Fetched {len(results)} records", flush=True)

    if len(batch) < batch_size:
        break

print(f"Fetched {len(results)} records total", flush=True)
print("Converting to DataFrame...", flush=True)

df = pd.DataFrame(results)
df.to_csv("EGFR_Kinase_IC50.csv", index=False)

print("CSV written!", flush=True)
print("Shape:", df.shape, flush=True)

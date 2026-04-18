import kagglehub
from kagglehub import KaggleDatasetAdapter

# put the exact filename printed in step 1:
file_path = "phishing_site_urls.csv"

df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "taruntiwarihp/phishing-site-urls",
    file_path,
)

print("Loaded rows:", len(df))
print(df.head())

df.to_csv("phishing_raw.csv", index=False)  # save locally
print("\nSaved as phishing_raw.csv")

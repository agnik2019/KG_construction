import requests
import json
import time
import os

# List of top 4 marketing journals with their ISSNs
TOP_MARKETING_JOURNALS = {
    "Journal of Marketing": "0022-2429",
    "Journal of Marketing Research": "0022-2437",
    "Journal of Consumer Research": "0093-5301",
    "Marketing Science": "0732-2399"
}

# Retry settings
MAX_RETRIES = 5
BASE_DELAY = 5  # Initial delay in seconds

# Output JSON file
json_filename = "top_marketing_journals_papers.json"
temp_filename = json_filename + ".tmp"

# Check if temp file exists (for resuming)
if os.path.exists(temp_filename):
    with open(temp_filename, "r", encoding="utf-8") as f:
        saved_papers = json.load(f)
else:
    saved_papers = []

# Function to fetch all papers from a specific journal using CrossRef
def fetch_all_papers_from_journal(issn, journal_name, year_range=(2015, 2025)):
    papers = []
    cursor = "*"  # Start pagination
    total_papers_fetched = 0

    while cursor:  # Keep fetching until no next cursor is available
        url = f"https://api.crossref.org/journals/{issn}/works?filter=from-pub-date:{year_range[0]},until-pub-date:{year_range[1]}&rows=100&cursor={cursor}"
        print(f"🔄 Fetching batch... Current cursor: {cursor}")

        for attempt in range(MAX_RETRIES):
            try:
                response = requests.get(url, timeout=15)  # Increase timeout slightly
                
                if response.status_code == 200:
                    data = response.json()
                    items = data.get("message", {}).get("items", [])

                    batch_papers = []
                    for item in items:
                        paper = {
                            "DOI": item.get("DOI", "N/A"),
                            "Title": item.get("title", ["N/A"])[0],
                            "Authors": [author.get("given", "") + " " + author.get("family", "") for author in item.get("author", [])] if "author" in item else "N/A",
                            "Abstract": item.get("abstract", "N/A"),
                            "Keywords": item.get("subject", "N/A"),
                            "Journal": journal_name,
                            "Publisher": item.get("publisher", "N/A"),
                            "Publication Date": item.get("created", {}).get("date-time", "N/A"),
                            "Citations": item.get("is-referenced-by-count", 0)
                        }
                        batch_papers.append(paper)

                    # Save progress dynamically after each batch
                    papers.extend(batch_papers)
                    saved_papers.extend(batch_papers)
                    total_papers_fetched += len(batch_papers)

                    with open(temp_filename, "w", encoding="utf-8") as temp_file:
                        json.dump(saved_papers, temp_file, indent=4)

                    print(f"✅ {len(batch_papers)} new papers saved from {journal_name} (Total: {total_papers_fetched})")

                    # Get next cursor (pagination)
                    new_cursor = data.get("message", {}).get("next-cursor")
                    if new_cursor:
                        print(f"🔹 Next cursor: {new_cursor}")
                        cursor = new_cursor  # Update cursor for next request
                    else:
                        print(f"🔴 No more pages available for {journal_name}. Stopping.")
                        return papers  # Stop fetching if no more pages

                    time.sleep(2)  # Wait to avoid rate limits
                    break  # Successful request, exit retry loop
                
                elif response.status_code in [500, 502, 503, 504]:
                    print(f"⚠️ Server error {response.status_code} for {journal_name}. Retrying in {BASE_DELAY ** (attempt+1)}s...")
                    time.sleep(BASE_DELAY ** (attempt+1))  # Exponential backoff
                    continue  # Retry request
                
                else:
                    print(f"⚠️ Failed to fetch papers for {journal_name}. Status Code: {response.status_code}")
                    return papers  # Stop on non-retryable errors
            
            except requests.exceptions.RequestException as e:
                print(f"❌ Request error for {journal_name} (Attempt {attempt+1}): {e}")
                time.sleep(BASE_DELAY ** (attempt+1))  # Exponential backoff

        print(f"❌ Skipping {journal_name} due to repeated failures.")
        return papers  # Return what was fetched before failure

# Fetch papers from all top 4 journals
for journal_name, issn in TOP_MARKETING_JOURNALS.items():
    print(f"📖 Fetching papers from {journal_name}...")
    fetch_all_papers_from_journal(issn, journal_name, year_range=(2015, 2025))

# Rename temp file to final JSON file after completion
os.rename(temp_filename, json_filename)

print(f"✅ Metadata for {len(saved_papers)} papers saved to {json_filename}.")

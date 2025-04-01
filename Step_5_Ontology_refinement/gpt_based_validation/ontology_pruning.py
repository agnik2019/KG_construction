# import json
# import pandas as pd

# # Load the new cleaned JSON file
# file_path = "/mnt/data/cleaned_hierarchy_gpt4o.json"
# with open(file_path, "r", encoding="utf-8") as f:
#     data = json.load(f)

# # Function to extract full hierarchy paths and associated entities
# def extract_paths_and_entities(cluster, path=None, results=None):
#     if path is None:
#         path = []
#     if results is None:
#         results = []

#     name = cluster.get("name")
#     if name:
#         current_path = path + [name]
#     else:
#         current_path = path  # Skip unnamed

#     subclusters = cluster.get("subclusters", {})
#     if not subclusters:
#         entities = cluster.get("entities", [])
#         if entities:
#             results.append({
#                 "Hierarchy Path": " → ".join(current_path),
#                 "Entities": ", ".join(entities)
#             })
#     else:
#         for subcluster in subclusters.values():
#             extract_paths_and_entities(subcluster, current_path, results)

#     return results

# # Extract paths and entities
# root_cluster = data.get("Cluster_llm_root", {})
# hierarchy_data = extract_paths_and_entities(root_cluster)

# # Convert to DataFrame and save to CSV
# df = pd.DataFrame(hierarchy_data)
# output_csv_path = "/mnt/data/hierarchy_paths_with_entities_cleaned.csv"
# df.to_csv(output_csv_path, index=False)

import os
import openai
import dotenv
import pandas as pd
import re
import time
from tqdm import tqdm

# Load environment variables
dotenv.load_dotenv()

# Azure OpenAI configuration
api_key = os.getenv("AZURE_OPENAI_API_KEY")
endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
deployment_name = 'gpt-4o'

openai.api_type = "azure"
openai.api_key = api_key
openai.api_base = endpoint
openai.api_version = "2024-02-15-preview"

# GPT call function
def get_llm_response(prompt):
    try:
        response = openai.ChatCompletion.create(
            engine=deployment_name,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=1500,
            temperature=0.7
        )
        return response.choices[0].message['content'].strip()
    except Exception as e:
        return f"ERROR: {str(e)}"

# Format prompt
def format_prompt(batch_rows):
    prompt = "Please evaluate the following hierarchy paths and their associated entities.\n\n"
    prompt += "For each entry:\n"
    prompt += "- Suggest a simplified or clearer version of the hierarchy path.\n"
    prompt += "- Identify any entities that are vague, irrelevant, or poorly grouped.\n\n"
    for i, row in enumerate(batch_rows, 1):
        prompt += f"### {i}. Path: {row['Hierarchy Path']}\nEntities: {row['Entities']}\n\n"
    prompt += "Please respond in this format:\n"
    prompt += "#### 1. Suggestions:\n- Simplified Path: ...\n- Entities to Remove: ...\n- Comment: ...\n\n"
    prompt += "#### 2. Suggestions:\n..."
    return prompt

# Parse GPT output
def parse_gpt_response(response_text, start_index, debug=False):
    if debug:
        print("\n===== RAW GPT OUTPUT START =====")
        print(response_text)
        print("===== RAW GPT OUTPUT END =====\n")

    # Updated pattern to support bold (**key:**) and optional whitespace
    pattern = (
        r"####\s*(\d+)\. Suggestions:\s*"
        r"-\s*\*\*Simplified Path:\*\*\s*(.*?)\s*"
        r"-\s*\*\*Entities to Remove:\*\*\s*(.*?)\s*"
        r"-\s*\*\*Comment:\*\*\s*(.*?)(?=\n####|\Z)"
    )

    matches = re.findall(pattern, response_text, re.DOTALL)
    parsed_output = []

    for match in matches:
        try:
            local_idx, path, entities, comment = match
            absolute_idx = start_index + int(local_idx) - 1
            parsed_output.append({
                "Index": absolute_idx,
                "Modified Hierarchy Path": path.strip(),
                "Modified Entities": entities.strip(),
                "Comment": comment.strip()
            })
        except Exception as e:
            print(f"⚠️ Error parsing suggestion {match}: {e}")
            continue

    return parsed_output



# Load data
df = pd.read_csv("hierarchy_paths_with_entities_cleaned.csv")

# Dynamically batch based on total character count
max_chars = 6000
batches = []
batch, index_map = [], []
current_len = 0

for idx, row in df.iterrows():
    chunk_len = len(f"Path: {row['Hierarchy Path']}\nEntities: {row['Entities']}\n\n")
    if current_len + chunk_len > max_chars:
        batches.append((batch.copy(), index_map.copy()))
        batch, index_map = [], []
        current_len = 0
    batch.append(row)
    index_map.append(idx)
    current_len += chunk_len

if batch:
    batches.append((batch.copy(), index_map.copy()))

# Run GPT-4o on each batch
all_outputs = []

for i, (batch_rows, batch_indices) in enumerate(tqdm(batches, desc="Processing Batches")):
    prompt = format_prompt(batch_rows)
    response = get_llm_response(prompt)
    if not response or response.startswith("ERROR"):
        print(f"⚠️ GPT Error on batch {i+1}: {response}")
        continue

    # Only print raw GPT response for the first batch
    parsed = parse_gpt_response(response, batch_indices[0], debug=(i == 0))
    all_outputs.extend(parsed)

# If nothing parsed, stop gracefully
if not all_outputs:
    raise ValueError("❌ No GPT output was parsed. Check formatting or prompt issues.")

# Convert to DataFrame and join back to original
refined_df = pd.DataFrame(all_outputs)
refined_df.set_index("Index", inplace=True)
final_df = df.copy()
final_df = final_df.join(refined_df, how="left")

# Save output
output_path = "gpt_refined_ontology_output.csv"
final_df.to_csv(output_path, index=False)
print(f"✅ Saved to: {output_path}")

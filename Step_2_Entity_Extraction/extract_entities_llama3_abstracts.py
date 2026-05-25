
import json
import re
import pandas as pd
import csv
from tqdm import tqdm
import textwrap
from transformers import pipeline
import torch
import os

# Configure LLaMA 3 Model
model_id = "meta-llama/Meta-Llama-3-8B-Instruct"  # Replace with your model ID
auth_token = os.getenv("HF_TOKEN")
if not auth_token:
    raise EnvironmentError("HF_TOKEN environment variable is required. Set it before running: export HF_TOKEN=\"<your-hf-token>\"")
# Set CUDA device
torch.cuda.set_device(2)
device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")

# Initialize pipeline
pipe = pipeline(
    "text-generation",
    model=model_id,
    model_kwargs={"torch_dtype": torch.float16},
    device=device,
    token=auth_token
)

def get_llama3_res(query):
    """
    Queries the LLaMA 3 model with the given prompt.
    """
    messages = [
        {"role": "system", "content": "You are a chatbot!"},
        {"role": "user", "content": query},
    ]

    prompt = pipe.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    terminators = [
        pipe.tokenizer.eos_token_id,
        pipe.tokenizer.convert_tokens_to_ids("<|eot_id|>")
    ]

    outputs = pipe(
        prompt,
        max_new_tokens=512,
        eos_token_id=terminators,
        do_sample=False,
        temperature=0.0,
        top_p=0.9,
    )

    res = outputs[0]["generated_text"][len(prompt):]
    return res.strip()


json_filename = "/home/asaha8/Adobe_phase_2/Summer_25/Ontology_Guided_prompting/top_marketing_journals_papers.json"
with open(json_filename, "r", encoding="utf-8") as f:
    data = json.load(f)

# Function to extract only abstract text using regex
def extract_clean_abstract(abstract_text):
    """
    Extracts and cleans abstract text by removing XML tags (e.g., <jats:title> and <jats:p>).
    """
    if not abstract_text or abstract_text == "N/A":
        return None

    # Remove JATS XML tags
    clean_abstract = re.sub(r"<.*?>", "", abstract_text)  # Remove all XML tags
    clean_abstract = re.sub(r'\s+', ' ', clean_abstract).strip()  # Remove excessive spaces

    return clean_abstract if clean_abstract else None

# Extract DOI and cleaned abstracts
doi_abstract_list = []
for entry in data:
    doi = entry.get("DOI", None)
    abstract = extract_clean_abstract(entry.get("Abstract", None))

    if doi and abstract:  # Exclude entries with missing abstracts
        doi_abstract_list.append((doi, abstract))


doi_abstract_list = doi_abstract_list[40:]


df = pd.read_csv("/home/asaha8/Adobe_phase_2/Summer_25/Ontology_Guided_prompting/mapped_marketing_relations_explained.csv")

level_2_nodes = df["Level 2"].tolist()

all_nodes = ["Marketing"]+ level_2_nodes

unique_labels = list(set(all_nodes))

print("Unique Labels:", unique_labels)
prompt = f"""
From the text below, extract high-quality, meaningful entities that match the following labels:

{unique_labels}

Instructions:
- Use **only** the labels provided above. Do not create new labels.
- An entity must be a specific, relevant phrase or term from the text — avoid generic words or repeated label names.
- Include only labels where entities were found; skip labels with no relevant entities.
- Extract entities **exactly as they appear** in the text.
- Return the output as a JSON object where keys are labels and values are lists of entities.
- Do not return explanations or empty labels — just the result.

Return format:
{{
    "Label1": [...],
    "Label2": [...],
    ...
}}
"""

instruction_value = prompt.strip()



output_csv = "entities_extracted_from_abstracts_3.csv"
file_exists = os.path.isfile(output_csv)

with open(output_csv, mode='a', newline='', encoding='utf-8') as csv_file:
    csv_writer = csv.writer(csv_file)

    # Write header if file does not exist
    if not file_exists:
        csv_writer.writerow(["entities", "source_abstract","DOI"])
    for l in doi_abstract_list:

        doi, abstract = l

        prompt = textwrap.dedent(f"""
            {instruction_value}

            Text:
            \"\"\"        
            {abstract}
            \"\"\"
        """)

        response = get_llama3_res(prompt)
        print(response)
        if response:
            try:
                # Extract all JSON-like blocks from the response
                matches = re.findall(r'\{[\s\S]*?\}', response)

                for raw_json in reversed(matches):  # Try the last match first
                    try:
                        result = json.loads(raw_json)
                        # If parsing succeeds, save it
                        csv_writer.writerow([json.dumps(result), abstract, doi])
                        csv_file.flush()
                        break  # Stop after saving the first valid JSON block
                    except json.JSONDecodeError:
                        continue  # Try earlier matches if parsing fails

            except Exception as e:
                print("Error processing response:", e)
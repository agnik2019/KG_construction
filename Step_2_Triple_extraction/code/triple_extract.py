import json
import re
import csv
from tqdm import tqdm
import textwrap
from transformers import pipeline
import torch
import os

# Configure LLaMA 3 Model
model_id = "meta-llama/Meta-Llama-3-8B-Instruct"  # Replace with your model ID
auth_token = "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"  # Replace with your Hugging Face token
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

# Load JSON file
json_filename = "top_marketing_journals_papers_400.json"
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


# Regex pattern to extract triples
pattern = r"\['(.*?)',\s*'(.*?)',\s*'(.*?)'\]"

# CSV file to save extracted triples
output_csv = "triples_extracted_from_abstracts.csv"
file_exists = os.path.isfile(output_csv)

with open(output_csv, mode='a', newline='', encoding='utf-8') as csv_file:
    csv_writer = csv.writer(csv_file)

    # Write header if file does not exist
    if not file_exists:
        csv_writer.writerow(["head", "relation", "tail", "source_abstract","DOI"])
        
    for l in doi_abstract_list:

        doi, abstract = l

        prompt = textwrap.dedent(f"""
            Given the following abstract, extract relational triplets in the format [Subject, Relation, Object].

            Examples:
            Text: The 17068.8 millimeter long ALCO RS-3 has a diesel-electric transmission.
            Triplets: [['ALCO RS-3', 'powerType', 'Diesel-electric transmission'], ['ALCO RS-3', 'length', '17068.8 (millimetres)']]

            Text: Alan Shepard was born on Nov 18, 1923 and selected by NASA in 1959. He was a member of the Apollo 14 crew.
            Triplets: [['Alan Shepard', 'bornOn', 'Nov 18, 1923'], ['Alan Shepard', 'participatedIn', 'Apollo 14']]

            Now, extract triplets from the following abstract:
            {abstract}
        """)

        response = get_llama3_res(prompt)
        if response:
            matches = re.findall(pattern, response)
            for match in matches:
                csv_writer.writerow([match[0], match[1], match[2], abstract, doi])
                csv_file.flush()  # Ensure progress is saved dynamically

print(f"✅ Triples from the second abstract saved to {output_csv}")
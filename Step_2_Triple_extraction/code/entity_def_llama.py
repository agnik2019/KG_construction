import re
import json
import pandas as pd
import torch
from tqdm import tqdm
from transformers import pipeline
import csv
import os

# -------------------- Configure LLaMA 3 Model -------------------- #
model_id = "meta-llama/Meta-Llama-3-8B-Instruct"  # Replace with your model ID
auth_token = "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"  # Replace with your Hugging Face token

# Initialize LLaMA 3 pipeline
torch.cuda.set_device(2)
device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")

pipe = pipeline(
    "text-generation",
    model=model_id,
    model_kwargs={"torch_dtype": torch.float16},
    device=device,
    token=auth_token
)

# -------------------- Function to Get LLaMA 3 Response -------------------- #
def get_llama3_res(query):
    """
    Queries the LLaMA 3 model with the given prompt and returns the response.
    """
    messages = [
        {"role": "system", "content": "You are a knowledge graph expert assisting in refining triples."},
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
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
    )

    res = outputs[0]["generated_text"][len(prompt):]
    return res.strip()

# -------------------- Function to Generate Definitions -------------------- #
def generate_definition(entity, entity_type, context):
    """
    Generate a natural language definition for the given entity (head, relation, or tail).
    """
    if pd.isna(entity) or entity.strip() == "":
        return "No definition available"  # Handle empty values

    prompt = f"""
    Please provide a brief description of the {entity_type} '{entity}' in the following format:
    
    '{entity}' is a [description].
    
    Context: {context}

    Example:
    - "Apple" is a round fruit with red, green, or yellow skin and crisp, juicy flesh.
    
    Now, describe '{entity}':
    """
    
    try:
        return get_llama3_res(prompt)
    except Exception as e:
        print(f"Error processing {entity}: {e}")
        return "Error generating definition"

# -------------------- Load CSV and Process Row by Row -------------------- #
input_file = "/home/asaha8/Adobe_phase_2/March_25/Triples_from_papers/triples_extracted_from_abstracts.csv"  # Replace with actual file path
output_file = "generated_definitions_papers.csv"

# Check if output file exists to append data
file_exists = os.path.exists(output_file)

# Read input CSV and process it row by row
with open(input_file, "r", encoding="utf-8") as infile, open(output_file, "a", encoding="utf-8", newline="") as outfile:
    reader = csv.DictReader(infile)
    fieldnames = reader.fieldnames + ["head_definition", "relation_definition", "tail_definition"]
    
    writer = csv.DictWriter(outfile, fieldnames=fieldnames)
    
    # Write header only if file is new
    if not file_exists:
        writer.writeheader()

    for row in tqdm(reader, desc="Processing Rows"):
        print(row["head"])
        # Generate definitions
        row["head_definition"] = generate_definition(row["head"], "entity", row["source_abstract"])
        row["relation_definition"] = generate_definition(row["relation"], "relation", row["source_abstract"])
        row["tail_definition"] = generate_definition(row["tail"], "entity", row["source_abstract"])

        # Write each processed row immediately to CSV
        writer.writerow(row)

        # Print progress every few rows for debugging
        if reader.line_num % 10 == 0:
            print(f"Processed {reader.line_num} rows...")

print(f"Definitions saved dynamically in {output_file}")

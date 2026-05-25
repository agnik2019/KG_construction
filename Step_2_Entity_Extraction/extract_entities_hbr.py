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

# Load your ontology labels
df = pd.read_csv("/home/asaha8/Adobe_phase_2/Summer_25/Ontology_Guided_prompting/mapped_marketing_relations_explained.csv")
level_2_nodes = df["Level 2"].tolist()
all_nodes = ["Marketing"] + level_2_nodes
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

def load_text_file(file_path):
    """
    Loads a text file safely.
    """
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as file:
            return file.read()
    except Exception as e:
        print(f"Error loading file {file_path}: {e}")
        return ""

def chunk_text(text, max_chunk_size=512, overlap_size=50):
    """
    Splits text into overlapping chunks.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += max_chunk_size - overlap_size  # Overlapping chunks
    return chunks

# Input and output paths
input_folder = "/home/asaha8/Adobe_phase_2/Jan_2025/text_op_hbr_2/cleaned"
output_csv = "entities_extracted_from_hbr_reports.csv"

# Check if output file exists
file_exists = os.path.isfile(output_csv)

with open(output_csv, mode='a', newline='', encoding='utf-8') as csv_file:
    csv_writer = csv.writer(csv_file)
    
    # Write header if file does not exist
    if not file_exists:
        csv_writer.writerow(["filename", "chunk_index", "entities", "chunk_text"])

    # Process all text files
    for root, _, files in os.walk(input_folder):
        for filename in files:
            if filename.endswith(".txt"):
                input_file = os.path.join(root, filename)
                print(f"Processing file: {input_file}")
                
                # Load and chunk the text
                text = load_text_file(input_file)
                if not text:
                    continue
                
                chunks = chunk_text(text, max_chunk_size=512, overlap_size=50)
                
                # Process each chunk
                for chunk_index, chunk in enumerate(chunks):
                    if not chunk.strip():  # Skip empty chunks
                        continue
                    
                    prompt = textwrap.dedent(f"""
                        {instruction_value}

                        Text:
                        \"\"\"        
                        {chunk}
                        \"\"\"
                    """)

                    try:
                        response = get_llama3_res(prompt)
                        print(f"Chunk {chunk_index} response: {response[:100]}...")  # Preview
                        
                        if response:
                            try:
                                # Extract all JSON-like blocks from the response
                                matches = re.findall(r'\{[\s\S]*?\}', response)
                                
                                for raw_json in reversed(matches):  # Try the last match first
                                    try:
                                        result = json.loads(raw_json)
                                        # If parsing succeeds, save it
                                        csv_writer.writerow([
                                            filename, 
                                            chunk_index, 
                                            json.dumps(result), 
                                            chunk
                                        ])
                                        csv_file.flush()
                                        print(f"Successfully processed chunk {chunk_index} from {filename}")
                                        break  # Stop after saving the first valid JSON block
                                    except json.JSONDecodeError:
                                        continue  # Try earlier matches if parsing fails
                                
                            except Exception as e:
                                print(f"Error processing response for {filename}, chunk {chunk_index}: {e}")
                                # Save the error information
                                csv_writer.writerow([
                                    filename, 
                                    chunk_index, 
                                    f"ERROR: {str(e)}", 
                                    chunk
                                ])
                                csv_file.flush()
                    
                    except Exception as e:
                        print(f"Error calling LLM for {filename}, chunk {chunk_index}: {e}")
                        # Save the error information
                        csv_writer.writerow([
                            filename, 
                            chunk_index, 
                            f"LLM_ERROR: {str(e)}", 
                            chunk
                        ])
                        csv_file.flush()

print("Entity extraction completed!")
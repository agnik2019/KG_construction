import json
import re
import pandas as pd
import csv
from tqdm import tqdm
import textwrap
from transformers import pipeline
import torch
import os
from sentence_transformers import SentenceTransformer, util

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


# Load KG
df_en = pd.read_csv("/home/asaha8/Adobe_phase_2/Feb_25/conceptnet_english_triples.csv")
df_en.dropna(inplace=True)
df_en['Head'] = df_en['Head'].str.lower()
df_en['Tail'] = df_en['Tail'].str.lower()
df_en['Relation'] = df_en['Relation'].str.lower()

# Get unique heads
unique_heads = df_en['Head'].unique().tolist()

# Cache files
embedding_file = "conceptnet_head_embeddings.pt"
heads_file = "conceptnet_head_list.txt"

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load or compute head embeddings
try:
    head_embeddings = torch.load(embedding_file)
    with open(heads_file, 'r') as f:
        unique_heads = [line.strip() for line in f]
    print("✅ Loaded cached embeddings.")
    head_embeddings = head_embeddings.to("cuda:2")

except FileNotFoundError:
    print("🧠 Computing and saving embeddings...")
    head_embeddings = model.encode(unique_heads, convert_to_tensor=True, device=torch.device("cuda:2"))
    torch.save(head_embeddings, embedding_file)
    with open(heads_file, 'w') as f:
        for h in unique_heads:
            f.write(f"{h}\n")
    print("✅ Embeddings saved.")

# --- Retrieval Function ---
def retrieve_topk_similar_triples(entity, top_k=5):
    entity = entity.lower()

    if entity in unique_heads:
        top_entities = [entity]
    else:
        entity_embedding = model.encode(entity, convert_to_tensor=True, device=torch.device("cuda:2"))
        cos_scores = util.pytorch_cos_sim(entity_embedding, head_embeddings)[0]
        top_results = torch.topk(cos_scores, k=top_k)
        top_entities = [unique_heads[idx] for idx in top_results[1]]

    result_df = df_en[df_en['Head'].isin(top_entities)]
    return top_entities, result_df




df = pd.read_csv("/home/asaha8/Adobe_phase_2/Summer_25/Ontology_Guided_prompting/entities_extracted_from_abstracts_2.csv")


# Assuming df is your DataFrame
rows = []

for _, row in df.iterrows():
    try:
        entity_dict = json.loads(row['entities'])
    except json.JSONDecodeError as e:
        print("Error decoding JSON:", e)
        continue

    for type_, entities in entity_dict.items():
        for entity in entities:
            rows.append({
                "entity": entity,
                "type": type_,
                "source_abstract": row["source_abstract"]
            })

# Create the flattened DataFrame
flat_df = pd.DataFrame(rows)

flat_df = flat_df.tail(10)

import pandas as pd

# Assuming your DataFrame is named `df`
# Also assuming retrieve_topk_similar_triples() and get_llama3_res() are already defined

results = []

for idx, row in flat_df.iterrows():
    entity = row['entity']
    source_abstract = row['source_abstract']

    # Step 1: Get top entities and top 20 triples
    top_entities, triples_df = retrieve_topk_similar_triples(entity)
    triples_df = triples_df[:20]  # top 20 triples only

    # Step 2: Format triples nicely
    triples_str = "\n".join(
        f"({head} | {rel} | {tail})" 
        for head, rel, tail in triples_df[['Head', 'Relation', 'Tail']].values
    )

    # Step 3: Create the query prompt
    query = (
        f"Given the following Input text :\n\n{source_abstract}\n\n"
        f"Please extract all triples related to '{entity}' from the above text. The triples must have  '{entity}' as the head node and be output strictly in triple format \n"
        f"Examples :\n{triples_str}\n\n"
    )

    # Step 4: Get LLaMA3 response
    try:
        llama_response = get_llama3_res(query)
        print("llama_response")
    except Exception as e:
        llama_response = f"Error: {e}"

    # Step 5: Store the result
    results.append({
        "entity": entity,
        "source_abstract": source_abstract,
        "top_entities": top_entities,
        "triples_used": triples_str,
        "llama3_response": llama_response
    })

# Convert results to DataFrame
response_df = pd.DataFrame(results)

# Optional: Save it
# response_df.to_csv("llama3_triples_explained.csv", index=False)

# Show a sample
print(response_df.head(2))
response_df.to_csv("sac_style_triples.csv")


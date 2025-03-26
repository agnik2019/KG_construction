import json
import os
from tqdm import tqdm
import copy
import re
import argparse
import traceback
import time

import csv
import textwrap
from transformers import pipeline
import torch
import os

import os
import openai
import dotenv
import json

# Load environment variables
dotenv.load_dotenv()

# Azure OpenAI configuration
api_key = os.getenv("AZURE_OPENAI_API_KEY")
endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
deployment_name = 'gpt-4o'

if not api_key or not endpoint or not deployment_name:
    raise ValueError("API key, endpoint, and deployment name must be set in environment variables.")

openai.api_type = "azure"
openai.api_key = api_key
openai.api_base = endpoint
openai.api_version = "2024-02-15-preview"

# Helper to interact with GPT-4o
def get_llm_response(prompt):
    try:
        response = openai.ChatCompletion.create(
            engine=deployment_name,
            messages=[
                {"role": "system", "content": "You are a helpful assistant simulating culturally contextual patient responses to health questions."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=1500,
            temperature=0.7
        )
        choice = response.choices[0]
        if hasattr(choice, 'message') and 'content' in choice.message:
            return choice.message['content'].strip()
        else:
            return "⚠️ No content returned in response."
    except Exception as e:
        return f"❌ An error occurred while generating response: {str(e)}"

# # Configure LLaMA 3 Model
# model_id = "meta-llama/Meta-Llama-3-8B-Instruct"  # Replace with your model ID
# auth_token = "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"  # Replace with your Hugging Face token
# # Set CUDA device
# torch.cuda.set_device(2)
# device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")

# # Initialize pipeline
# pipe = pipeline(
#     "text-generation",
#     model=model_id,
#     model_kwargs={"torch_dtype": torch.float16},
#     device=device,
#     token=auth_token
# )

# def get_llm_response(query):
#     """
#     Queries the LLaMA 3 model with the given prompt.
#     """
#     messages = [
#         {"role": "system", "content": "You are a chatbot! Always respond in valid JSON format."},
#         {"role": "user", "content": query},
#     ]

#     prompt = pipe.tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True
#     )

#     terminators = [
#         pipe.tokenizer.eos_token_id,
#         pipe.tokenizer.convert_tokens_to_ids("<|eot_id|>")
#     ]

#     outputs = pipe(
#         prompt,
#         max_new_tokens=512,
#         eos_token_id=terminators,
#         do_sample=False,
#         temperature=0.0,
#         top_p=0.9,
#     )

#     res = outputs[0]["generated_text"][len(prompt):]
#     print("🔍 LLM Raw Response:\n", res)  # Debugging output

#     return res.strip()


####################
# Prompt Templates
####################

NAME_CLUSTER_PROMPT = '''Given the following entities from a cluster: {entities}.
Provide a name for these entities which can describe them uniformly as a cluster.
Name: '''



SPLIT_CLUSTER_PROMPT = '''Given entities from the cluster '{cluster_name}'.

Analyze the entities and determine if they can be grouped into distinct and meaningful sub-clusters based on their characteristics, themes, or genres.
If sub-clusters can be formed, provide a clear and concise name for each sub-cluster that represents the common attribute of its entities.
Each sub-cluster should be given a new name that uniformly describes its entities. There needs to be differentiation in the names of different clusters.
The number of sub-clusters should be two.
If the entities are already well-grouped and don't require further sub-clustering, simply provide the original cluster.


Provide the output in the following JSON format:
```json
{{
    "Sub-cluster 1 Name": ["Entity 1", "Entity 2", ...],
    "Sub-cluster 2 Name": ["Entity 3", "Entity 4", ...],
}}
```

Example:
Cluster: {split_example_cluster_name}
Entities: {split_example_entities}
Output: {split_example_subclusters}

Cluster: {cluster_name}
Entities: {entities}
Output: '''



UPDATE_TWO_CLUSTERS_PROMPT = '''Given the cluster A '{cluster_name_1}': [{entities_1}];
and the cluster B '{cluster_name_2}': [{entities_2}].

IMPORTANT: Your response **must** be in **valid JSON format**. Do not include any extra text before or after the JSON block.


Analyze two clusters and their entities and determine the update mode:
Update Mode 1 - Create New Cluster C: these two clusters cannot be merged, and no cluster belongs to any other.
Update Mode 2 - Merge Cluster A and B: these two clusters can be merged. The name of two clusters should be similar and entities from two clusters should be similar.
Update Mode 3 - Cluster A Covers Cluster B: cluster B belongs to cluster A. cluster B is a subcluster of cluster A. The name of cluster A should uniformly describe the entities from cluster A and the name of cluster B.
Update Mode 4 - Cluster B Covers Cluster A: cluster A belongs to cluster B. cluster A is a subcluster of cluster B. The name of cluster B should uniformly describe the entities from cluster B and the name of cluster A.

You need to select a update mode based on two clusters.
If you select mode 1, you should also suggest a name of new cluster. The new cluster name should uniformly describe two clusters.
If you select mode 2, you should suggest a name of merged cluster. The new name should be similar to cluster A and B.

Example:
Cluster A 'Thermal Insulators': [cork, fiberglass, foam];
Cluster B 'Electrical Conductors': [copper, aluminum, gold];
Select Mode 1.

Cluster A 'Sedans': [Toyota Camry, Honda Accord, Ford Fusion];
Cluster B 'SUVs': [Honda CR-V, Toyota RAV4, Ford Escape];
Select Mode 2.

Cluster A 'Feline Species': [lions, tigers, cheetahs];
Cluster B 'House Cats': [Siamese, Persian, Maine Coon];
Select Mode 3.

Cluster A 'Leafy Vegetables': [lettuce, spinach, kale];
Cluster B 'Root Vegetables': [carrots, potatoes, beets];
Select Mode 4.


Provide the output in the following JSON format:
```json
{{
    "update_mode": 1 or 2 or 3 or 4,
    "name": "merged cluster name or new cluster name"
}}
```

Output: '''



def extract_json_from_llm_output(text):
    print("Raw LLM Output:", text)  # Print the raw response for debugging
    pattern = r"```json\n([\s\S]+?)\n```"
    matched_json = re.search(pattern, text)
    
    if matched_json:
        extracted_json = matched_json.group(1)
        return json.loads(extracted_json)
    else:
        # Backup plan
        pattern = r"\{.*?\}"
        matched_json = re.search(pattern, text, re.DOTALL)
        if matched_json:
            extracted_json = matched_json.group()
            return json.loads(extracted_json)
        else:
            print("❌ No JSON structure found in LLM output.")
            raise ValueError('No JSON structure found.')



# def llm_name_cluster(entities):
#     entities_str = ', '.join(entities)
#     name = get_llm_response(NAME_CLUSTER_PROMPT.format(entities=entities_str))
#     return name
def llm_name_cluster(entities):
    if not entities or not isinstance(entities, list):  # Ensure entities are valid
        return "General Cluster"  # Provide a default fallback name

    entities_str = ', '.join(entities[:10])  # Limit number of entities in prompt
    name = get_llm_response(NAME_CLUSTER_PROMPT.format(entities=entities_str)).strip()

    # If the model response is empty, use a fallback name
    if not name or len(name) < 3:  # Ensure a valid name was returned
        return f"Cluster with {len(entities)} entities"

    return name


split_example_cluster_name = "Movies"
split_example_entities = ', '.join(["The Godfather", "The Shawshank Redemption", "The Dark Knight", "Forrest Gump", "Inception", "The Matrix"])
split_example_subclusters = json.dumps({
    "Drama": ["The Godfather", "The Shawshank Redemption", "Forrest Gump"],
    "Action": ["The Dark Knight", "Inception", "The Matrix"],
})


def llm_split_cluster(cluster_name, entities):
    entities_str = ', '.join(entities)
    while True: 
        try:
            llm_output = get_llm_response(SPLIT_CLUSTER_PROMPT.format(
                cluster_name=cluster_name,
                entities=entities_str,
                split_example_cluster_name=split_example_cluster_name,
                split_example_entities=split_example_entities,
                split_example_subclusters=split_example_subclusters
            ))
            clusters = extract_json_from_llm_output(llm_output)
            break
        except Exception as e:
            # print('Call LLM Error.')
            # print(e)
            # continue
            print('Split failure.')
            # we assume it is hard for llms to split, so return the original cluster
            return {cluster_name: entities}
    return clusters


def llm_update_two_clusters(cluster_name_1, entities_1, cluster_name_2, entities_2):
    entities_1 = [entity for entity in entities_1 if entity is not None][:20]
    entities_2 = [entity for entity in entities_2 if entity is not None][:20]
    entities_str_1 = ', '.join(entities_1)
    entities_str_2 = ', '.join(entities_2)
    while True:
        try:
            llm_output = get_llm_response(UPDATE_TWO_CLUSTERS_PROMPT.format(
                cluster_name_1=cluster_name_1,
                entities_1=entities_str_1,
                cluster_name_2=cluster_name_2,
                entities_2=entities_str_2
            ))
            structured_output = extract_json_from_llm_output(llm_output)

            update_mode = structured_output['update_mode']
            name = structured_output['name']
            break
        except Exception as e:
            print('Call LLM Error.')
            print(e)
            continue
    return update_mode, name


####################
# Hyperparameters
####################

MIN_ENTITIES_IN_LEAF = 10

MAX_ENTITIES_IN_LEAF = 30


####################
# Algorithm
####################


# construct hierarchy from leaf to bottom
def construct_bot_hierarchy(initial_hierarchy):
    current_cluster_id = 0

    def recursion_construct_bot_hierarchy(root):
        nonlocal current_cluster_id

        if isinstance(root, list):
            if len(root) < MIN_ENTITIES_IN_LEAF or MAX_ENTITIES_IN_LEAF < len(root):
                return
            
            cluster_entities = root
            cluster_name = llm_name_cluster(cluster_entities)  # Get cluster name from LLaMA

            splitted_clusters = llm_split_cluster(cluster_name, cluster_entities)
            print(splitted_clusters)

            if len(splitted_clusters) == 1:
                return {"name": cluster_name, "entities": cluster_entities}  # Store name + entities

            new_cluster_dict = {"name": cluster_name, "subclusters": {}}  # Use "subclusters" key

            for name, entities in splitted_clusters.items():
                current_full_cluster_id = 'Cluster_llm_bot_' + str(current_cluster_id)
                new_cluster_dict["subclusters"][current_full_cluster_id] = {
                    "name": name,  # Save sub-cluster name
                    "entities": entities
                }
                current_cluster_id += 1

            return new_cluster_dict  # Return structured dictionary with names

        else:
            for key, subcluster in list(root.items()):
                new_subcluster = recursion_construct_bot_hierarchy(subcluster)
                if new_subcluster:
                    root[key] = new_subcluster  # Update structure with names

    recursion_construct_bot_hierarchy(initial_hierarchy)
    return initial_hierarchy


# construct hierarchy from bottom to top
def construct_top_hierarchy(initial_hierarchy):

    def recursion_construct_top_hierarchy(root):
        # If root is not a dictionary, return it as a leaf node with a name
        if not isinstance(root, dict):
            return {
                "name": llm_name_cluster([root]) if isinstance(root, str) else "Unnamed Cluster",
                "entities": [root] if isinstance(root, str) else root
            }

        keys = list(root.keys())

        # If there's only one key, no need to merge clusters
        if len(keys) == 1:
            return recursion_construct_top_hierarchy(root[keys[0]])

        left_key, left_value = keys[0], root[keys[0]]
        right_key, right_value = keys[1], root[keys[1]]

        # Recursively process left and right children
        left_value = recursion_construct_top_hierarchy(left_value)
        right_value = recursion_construct_top_hierarchy(right_value)

        # Ensure subclusters exist
        if "subclusters" not in left_value:
            left_value["subclusters"] = {}

        if "subclusters" not in right_value:
            right_value["subclusters"] = {}

        left_children = left_value.get("entities", []) + list(left_value["subclusters"].keys())
        right_children = right_value.get("entities", []) + list(right_value["subclusters"].keys())

        while True:
            update_mode, new_cluster_name = llm_update_two_clusters(
                left_value["name"], left_children, right_value["name"], right_children
            )

            if update_mode == 1:  # Create new cluster
                updated_hierarchy = {
                    "name": new_cluster_name,
                    "subclusters": {
                        left_key: left_value,
                        right_key: right_value
                    }
                }
            elif update_mode == 2:  # Merge clusters
                updated_hierarchy = {
                    "name": new_cluster_name,
                    "subclusters": {**left_value["subclusters"], **right_value["subclusters"]}
                }
            elif update_mode == 3:  # Left cluster covers right cluster
                left_value["subclusters"][right_key] = right_value
                updated_hierarchy = left_value
            elif update_mode == 4:  # Right cluster covers left cluster
                right_value["subclusters"][left_key] = left_value
                updated_hierarchy = right_value
            else:
                continue
            break

        return updated_hierarchy

    refined_hierarchy = recursion_construct_top_hierarchy(list(initial_hierarchy.values())[0])
    return {'Cluster_llm_root': refined_hierarchy}



def reformat_hierarchy(initial_hierarchy):
    current_id = 0
    
    def recursion_reformat_hierarchy(root):
        if "entities" in root:  # If it's a leaf cluster, keep name and entities
            return {
                "name": root["name"],
                "entities": root["entities"]
            }

        reformatted_subclusters = {}
        for key, subcluster in root.get("subclusters", {}).items():
            reformatted_subclusters[key] = recursion_reformat_hierarchy(subcluster)

        return {
            "name": root["name"],  # Preserve cluster name
            "subclusters": reformatted_subclusters  # Keep structured hierarchy
        }
    
    refined_hierarchy = recursion_reformat_hierarchy(list(initial_hierarchy.values())[0])
    return {'Cluster_llm_root': refined_hierarchy}


# main
def llm_refine_hierarchical_knowledge(initial_hierarchy):
    start_time = time.time()

    # 1. construct hierarchical knowledge below the clusters (bot hierarchical knowledge)
    print('Constructing bot hierarchy...')
    if os.path.exists(f'./outputs/step1_res.json'):
        with open(f'./outputs/step1_res.json') as f:
            tmp_hierarchy = json.load(f)
    else:
        tmp_hierarchy = construct_bot_hierarchy(initial_hierarchy)
        with open(f'./outputs/step1_res.json', 'w') as f:
            json.dump(tmp_hierarchy, f)
    # tmp_hierarchy = initial_hierarchy

    phase1_end_time = time.time()
    phase1_time = (phase1_end_time - start_time) / 3600
    print('Phase 1 time:', phase1_time)

    # 2. construct hierarchical knowledge above the clusters (top hierarchical knowledge)
    print('Constructing top hierarchy...')
    if os.path.exists(f'./outputs/step2_res.json'):
        with open(f'./outputs/step2_res.json') as f:
            refined_hierarchy = json.load(f)
    else:
        refined_hierarchy = construct_top_hierarchy(tmp_hierarchy)
        with open(f'./outputs/step2_res.json', 'w') as f:
            json.dump(refined_hierarchy, f)

    phase2_end_time = time.time()
    phase2_time = (phase2_end_time - phase1_end_time) / 3600
    print('Phase 2 time:', phase2_time)

    # 3. reformat
    print('Reformatting...')
    refined_hierarchy = reformat_hierarchy(refined_hierarchy)

    return refined_hierarchy




if __name__ == '__main__':


    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    # Load the full hierarchy
    json_file = "/home/asaha8/Adobe_phase_2/March_25/Triples_from_papers/Ontology_development/ip_op/ip_op/seed_hierarchy.json"

    with open(json_file) as f:
        full_hierarchy = json.load(f)

    # Extract a sample (modify based on the structure of your data)
    # sample_size = 5  # Adjust this to test different sizes
    # sample_hierarchy = dict(list(full_hierarchy.items())[:sample_size])

    # # Print the sample to verify structure
    # print("🔍 Sample Hierarchy Loaded:")
    # print(json.dumps(sample_hierarchy, indent=4))

    # Now test the hierarchy refinement process on the sample
    refined_sample_hierarchy = llm_refine_hierarchical_knowledge(full_hierarchy)

    # Save the sample output for inspection
    sample_output_file = "refined_hier_name.json"

    with open(sample_output_file, "w") as f:
        json.dump(refined_sample_hierarchy, f, indent=4)

    print(f"✅ Sample hierarchy processed and saved as {sample_output_file}")

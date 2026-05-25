import os
import re
import csv
import json
import copy
import random
import logging
import pathlib
import numpy as np
from tqdm import tqdm
from typing import List
from pathlib import Path
from functools import partial
from importlib import reload
import torch
import time
import pathlib
import logging
from typing import List, Tuple, Dict, Any, Optional
from tqdm import tqdm
from collections import defaultdict
import pandas as pd

from tqdm import trange



import utils.llm_utils as llm_utils
from utils.e5_mistral_utils import MistralForSequenceEmbedding
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer

import signal
import json
from datetime import datetime

def _append_jsonl(path: str, obj: dict) -> None:
    pathlib.Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def _read_processed_indices_from_csv(csv_path: str) -> set:
    if not os.path.exists(csv_path):
        return set()
    try:
        # Read only the columns we need; robust for large files
        done = set()
        with open(csv_path, "r", encoding="utf-8") as f:
            header = f.readline().strip().split(",")
            idx_col = header.index("global_index")
            iter_col = header.index("iteration")
            for line in f:
                parts = line.rstrip("\n").split(",")
                if len(parts) <= max(idx_col, iter_col):
                    continue
                done.add((int(parts[idx_col]), int(parts[iter_col])))
        return done
    except Exception:
        # Fallback: if CSV is malformed, start fresh
        return set()

class GracefulKiller:
    def __init__(self):
        self.stop = False
        signal.signal(signal.SIGINT, self._set_stop)
        signal.signal(signal.SIGTERM, self._set_stop)
    def _set_stop(self, *args):
        self.stop = True

def _write_progress(progress_path: str, payload: dict) -> None:
    pathlib.Path(os.path.dirname(progress_path)).mkdir(parents=True, exist_ok=True)
    with open(progress_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

def _now():
    return datetime.utcnow().isoformat() + "Z"

logger = logging.getLogger(__name__)
HF_TOKEN = os.getenv("HF_TOKEN")
if HF_TOKEN is None:
    raise EnvironmentError("HF_TOKEN environment variable is required. Set it before running: export HF_TOKEN=\"<your-hf-token>\"")
CUDA_DEVICE_INDEX = int(os.getenv("CUDA_DEVICE_INDEX", "0"))
DEVICE = torch.device(f"cuda:{CUDA_DEVICE_INDEX}" if torch.cuda.is_available() else "cpu")
torch.cuda.set_device(CUDA_DEVICE_INDEX)

def _safe_make_output_dir(base_dir: Optional[str]) -> Optional[str]:
    if base_dir is None:
        return None
    if not os.path.exists(base_dir):
        pathlib.Path(base_dir).mkdir(parents=True, exist_ok=True)
        return base_dir
    ts = time.strftime("%Y%m%d_%H%M%S")
    new_dir = f"{base_dir}_{ts}"
    logger.warning(f"Output dir '{base_dir}' exists; using '{new_dir}'")
    pathlib.Path(new_dir).mkdir(parents=True, exist_ok=True)
    return new_dir

def _append_rows_to_csv(csv_path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    file_exists = os.path.exists(csv_path)
    fieldnames = ["global_index", "iteration", "head", "relation", "tail", "chunk_text"]
    mode = "a" if file_exists else "w"
    with open(csv_path, mode, newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            w.writeheader()
        w.writerows(rows)
        f.flush()


class E5MistralWrapper:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def encode(self, text, prompt_name=None):
        # prompt_name == "sts_query" → treat as query
        role = "query" if prompt_name == "sts_query" else "passage"
        def _embed_one(t):
            return llm_utils.get_embedding_e5mistral(self.model, self.tokenizer, t, role=role)
        if isinstance(text, str):
            return _embed_one(text)
        return np.stack([_embed_one(t) for t in text])



def _unit(x):
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x)
    return x / n if n > 0 else x
 # cosine



class SchemaRetriever:
    def __init__(
        self, target_schema_dict: dict, embedding_model, embedding_tokenizer=None, finetuned_e5mistral=False
    ) -> None:
        self.target_schema_dict = target_schema_dict
        self.embedding_model = embedding_model
        self.embedding_tokenizer = embedding_tokenizer
        self.finetuned_e5mistral = finetuned_e5mistral
        self.target_schema_embedding_dict = {}
        self.update_schema_embedding_dict()

    def update_schema_embedding_dict(self):
        for relation, relation_definition in self.target_schema_dict.items():
            if relation in self.target_schema_embedding_dict:
                continue
            if self.finetuned_e5mistral:
                embedding = llm_utils.get_embedding_e5mistral(
                    self.embedding_model,
                    self.embedding_tokenizer,
                    relation_definition,
                    role="passage",
                )
            else:
                embedding = llm_utils.get_embedding_sts(
                    self.embedding_model,
                    relation_definition,
                    prompt="Instruct: Retrieve descriptions of relations that are present in the given text.\nQuery: ",
                )
            # ensure numpy
            if hasattr(embedding, "detach"):
                embedding = embedding.detach().float().cpu().numpy()
            self.target_schema_embedding_dict[relation] = embedding

    def retrieve_relevant_relations(self, query_input_text: str, top_k=4):
        target_relation_list = list(self.target_schema_embedding_dict.keys())
        target_relation_embedding_list = list(self.target_schema_embedding_dict.values())
        # Early return if no target relations
        if len(target_relation_embedding_list) == 0:
            return []

        # get query embedding and ensure numpy 1D
        if self.finetuned_e5mistral:
            query_embedding = llm_utils.get_embedding_e5mistral(
                self.embedding_model,
                self.embedding_tokenizer,
                query_input_text,
                role="query",
            )
        else:
            query_embedding = llm_utils.get_embedding_sts(
                self.embedding_model,
                query_input_text,
                prompt="Instruct: Retrieve descriptions of relations that are present in the given text.\nQuery: ",
            )
        if hasattr(query_embedding, "detach"):
            query_embedding = query_embedding.detach().float().cpu().numpy()

        # stack to (N, D)
        target_matrix = np.vstack([_unit(v) for v in target_relation_embedding_list])  # (N, D)
        q = _unit(query_embedding)
        scores = target_matrix @ q

        highest_score_indices = np.argsort(-scores)
        return [target_relation_list[idx] for idx in highest_score_indices[:top_k]]


class SchemaDefiner:
    def define_schema(
        self,
        input_text_str: str,
        extracted_triplets_list: List[str],
        few_shot_examples_str: str,
        prompt_template_str: str,
    ) -> List[List[str]]:
        relations_present = set()
        for t in extracted_triplets_list:
            relations_present.add(t[1])

        filled_prompt = prompt_template_str.format_map(
            {
                "text": input_text_str,
                "few_shot_examples": few_shot_examples_str,
                "relations": relations_present,
                "triples": extracted_triplets_list,
            }
        )
       
        completion = llm_utils.generate_completion_transformers(filled_prompt)
        relation_definition_dict = llm_utils.parse_relation_definition(completion)
        
        # missing_relations = [rel for rel in relations_present if rel not in relation_definition_dict]
        # if len(missing_relations) != 0:
        #     logger.debug(f"Relations {missing_relations} are missing from the relation definition!")
        # return relation_definition_dict

        # Normalize keys like "* hasproperty" → "hasproperty"; drop headers like "Here are the relation descriptions"
        normalized = {}
        for k, v in relation_definition_dict.items():
            if not k or not isinstance(k, str):
                continue
            key = k.strip()
            if key.lower().startswith("here are"):
                continue
            # strip leading bullets/colons
            if key.startswith("*"):
                key = key[1:].strip()
            if key.endswith(":"):
                key = key[:-1].strip()
            normalized[key] = v

        # Backfill any relations we saw in triples but didn’t get a definition for
        # for rel in relations_present:
        #     if rel not in normalized:
        #         normalized[rel] = f"'{rel}': a relation indicating that the subject {rel} the object."

        return normalized

class SchemaCanonicalizer:
    def __init__(
        self,
        target_schema_dict: dict,
        embedder: SentenceTransformer,
    ) -> None:
        # assert verify_openai_model is not None or (verify_model is not None and verify_tokenizer is not None)
        # self.verifier_model = verify_model
        # self.verifier_tokenizer = verify_tokenizer
        # self.verifier_openai_model = verify_openai_model
        self.schema_dict = target_schema_dict
        self.embedder = embedder
        self.schema_embedding_dict = {}

        print("Embedding target schema...")
        for relation, relation_definition in tqdm(target_schema_dict.items()):
            embedding = self.embedder.encode(relation_definition, prompt_name="sts_passage")
            embedding = np.asarray(embedding, dtype=np.float32)
            embedding = np.nan_to_num(embedding, nan=0.0, posinf=0.0, neginf=0.0)
            n = np.linalg.norm(embedding)
            if n > 0:
                embedding = embedding / n
            self.schema_embedding_dict[relation] = embedding

    def retrieve_similar_relations(self, query_relation_definition: str, top_k=4):
        target_relation_list = list(self.schema_embedding_dict.keys())
        target_relation_embedding_list = list(self.schema_embedding_dict.values())

        # if hasattr(self.embedder, 'prompts') and "sts_query" in self.embedder.prompts:
        query_embedding = self.embedder.encode(query_relation_definition, prompt_name="sts_query")
   


        # stack schema vectors
        target_matrix = np.vstack(target_relation_embedding_list).astype(np.float32)

        # l2-normalize rows (in case something slipped through)
        row_norms = np.linalg.norm(target_matrix, axis=1, keepdims=True)
        row_norms = np.maximum(row_norms, 1e-8)
        target_matrix = target_matrix / row_norms

        # query embedding already normalized by step (1), but we can re-check
        q = np.asarray(query_embedding, dtype=np.float32)
        q = np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
        qn = np.linalg.norm(q)
        if qn > 0:
            q = q / qn

        # cosine similarity
        scores = target_matrix @ q

        # DEBUG: surface if any NaNs remain
        if not np.isfinite(scores).all():
            print("[WARN] Non-finite scores detected. norms:",
                "q_norm=", float(qn),
                "row_norm_min=", float(row_norms.min()),
                "row_norm_max=", float(row_norms.max()))
            scores = np.nan_to_num(scores, nan=-1e9)  # push bad ones to bottom

        # scores shape: (N,)
        scores = np.array(target_relation_embedding_list) @ np.array(query_embedding)
        order = np.argsort(-scores)

        # slice to top_k
        order = order[:top_k]
        ranked = [(target_relation_list[i], float(scores[i])) for i in order]
        # descriptions dict for convenience
        desc = {rel: self.schema_dict[rel] for rel, _ in ranked}
        # DEBUG: print out candidates
        print(f"[DEBUG] Candidates for def='{query_relation_definition[:60]}...':")
        for rel, s in ranked:
            print(f"    - {rel:16s}  score={s:.4f}")

        return desc, [s for _, s in ranked]


    def llm_verify(
        self,
        input_text_str: str,
        query_triplet: List[str],
        query_relation_definition: str,
        prompt_template_str: str,
        candidate_relation_definition_dict: dict,
        relation_example_dict: dict = None,
    ):
        import re

        # Build choices A, B, C, ...
        choice_letters_list = []
        choices = ""
        candidate_relations = list(candidate_relation_definition_dict.keys())
        candidate_relation_descriptions = list(candidate_relation_definition_dict.values())

        for idx, rel in enumerate(candidate_relations):
            choice_letter = chr(ord("@") + idx + 1)  # 'A', 'B', ...
            choice_letters_list.append(choice_letter)
            choices += f"{choice_letter}. '{rel}': {candidate_relation_descriptions[idx]}\n"
            if relation_example_dict is not None:
                ex = relation_example_dict.get(rel)
                if ex:
                    ex0 = ex[0] if isinstance(ex, list) else ex
                    if isinstance(ex0, dict) and "triple" in ex0 and "sentence" in ex0:
                        choices += f"Example: '{ex0['triple']}' can be extracted from '{ex0['sentence']}'\n"

        none_letter = chr(ord("@") + len(candidate_relations) + 1)
        choices += f"{none_letter}. None of the above.\n"

        verification_prompt = prompt_template_str.format_map(
            {
                "input_text": input_text_str,
                "query_triplet": query_triplet,
                "query_relation": query_triplet[1],
                "query_relation_definition": query_relation_definition,
                "choices": choices,
            }
        )
        print(f"Verification Prompt : {verification_prompt}")

        llama_response = llm_utils.generate_completion_transformers(verification_prompt)
        print(f"Verification Results : {llama_response}")

        # Parse selected option letter robustly
        m = re.search(r"\b([A-Z])\b", llama_response) or re.search(r"answer\s+is\s+([A-Z])", llama_response, re.I)
        selected_letter = m.group(1).upper() if m else None

        # Prepare audit record (final_relation set by caller)
        audit = {
            "original_triplet": [query_triplet[0], query_triplet[1], query_triplet[2]],
            "definition": query_relation_definition,
            "llama_response": llama_response,
            "choices_presented": candidate_relations + ["None of the above"],
            "selected_option": selected_letter if selected_letter in (choice_letters_list + [none_letter]) else None,
            "final_relation": None,  # caller will fill
        }

        # If a valid letter chosen and not 'None of the above', return a NEW tuple
        if selected_letter in choice_letters_list:
            idx_chosen = choice_letters_list.index(selected_letter)
            chosen_relation = candidate_relations[idx_chosen]
            new_triplet = (query_triplet[0], chosen_relation, query_triplet[2])
            audit["final_relation"] = chosen_relation
            return new_triplet, audit

        # Otherwise we signal no canonicalization; caller may enrich or keep original
        return None, audit



    def canonicalize(
        self,
        input_text_str: str,
        open_triplet,
        open_relation_definition_dict: dict,
        verify_prompt_template: str,
        enrich=False,
    ):
        open_relation = open_triplet[1]

        if open_relation in self.schema_dict:
            # already canonical; produce a tiny audit anyway
            audit = {
                "original_triplet": [open_triplet[0], open_triplet[1], open_triplet[2]],
                "definition": self.schema_dict[open_relation],
                "llama_response": "",
                "choices_presented": [],
                "selected_option": None,
                "final_relation": open_relation,
            }
            return open_triplet, {}, audit

        candidate_relations = []
        candidate_scores = []
        audit = None

        if len(self.schema_dict) != 0:
            if open_relation not in open_relation_definition_dict:
                canonicalized_triplet = None
                # create minimal audit
                audit = {
                    "original_triplet": [open_triplet[0], open_triplet[1], open_triplet[2]],
                    "definition": "",
                    "llama_response": "",
                    "choices_presented": [],
                    "selected_option": None,
                    "final_relation": None,
                }
            else:
                candidate_relations, candidate_scores = self.retrieve_similar_relations(
                    open_relation_definition_dict[open_relation],
                    # top_k=len(self.schema_embedding_dict),   
                    top_k = 4,
                )
                canonicalized_triplet, audit = self.llm_verify(
                    input_text_str,
                    open_triplet,
                    open_relation_definition_dict[open_relation],
                    verify_prompt_template,
                    candidate_relations,
                    None,
                )
        else:
            canonicalized_triplet = None
            audit = {
                "original_triplet": [open_triplet[0], open_triplet[1], open_triplet[2]],
                "definition": open_relation_definition_dict.get(open_relation, ""),
                "llama_response": "",
                "choices_presented": [],
                "selected_option": None,
                "final_relation": None,
            }

        # If verifier didn’t pick a candidate
        if canonicalized_triplet is None:
            if enrich:
                # safe lookup + default definition
                rel_def = open_relation_definition_dict.get(open_relation) or (
                    f"'{open_relation}': a relation indicating that the subject {open_relation} the object (auto-filled)."
                )
                self.schema_dict[open_relation] = rel_def
                emb = self.embedder.encode(rel_def, prompt_name="sts_query") if (
                    hasattr(self.embedder, 'prompts') and "sts_query" in self.embedder.prompts
                ) else self.embedder.encode(rel_def)
                self.schema_embedding_dict[open_relation] = emb
                canonicalized_triplet = open_triplet
                if audit is not None:
                    audit["final_relation"] = open_relation
            else:
                # keep it unresolved; final_relation stays None
                pass

        return canonicalized_triplet, dict(zip(candidate_relations, candidate_scores)), audit


class KGExtractor:
    def __init__(self, config: dict):
        self.config = config
        self.schema = config.get("schema", {})
        self.enrich_schema = config.get("enrich_schema", False)

        # --- Load E5-Mistral ONCE ---
        self.e5_model, self.e5_tok = self.load_model(
            config["sc_embedder_name"],  # same path as sr
            config["sc_embedder_type"]
        )
        # Wrapper with .encode() for canonicalizer
        self.sc_embedder = E5MistralWrapper(self.e5_model, self.e5_tok)

        # If you had a separate SR load, REMOVE it. Reuse the same objects:
        self.sr_llm_name = self.e5_model        # keep names for your code paths
        self.sr_embedder = self.e5_tok

        # Load prompt templates
        self.sd_template_file_path = config["sd_template_file"]
        self.sd_few_shot_example_file_path = config["sd_few_shot_examples"]
        self.sc_template_file_path = config["sc_template_file"]
        
    def load_model(self, model_name, model_type):
        logger.info(f"Loading model {model_name}")
        if model_type == "hf":
            model = MistralForSequenceEmbedding.from_pretrained(
                model_name,
                torch_dtype=torch.float32,        # switch to torch.float16 once stable
                attn_implementation="eager",
            )
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = "right"

            if torch.cuda.is_available():
                cuda_idx = int(os.getenv("CUDA_DEVICE_INDEX", "0"))
                model.to(f"cuda:{cuda_idx}")
            model.eval()
            return (model, tokenizer)

        elif model_type == "sts":
            model = SentenceTransformer(model_name, trust_remote_code=True)
            return model

        print("Error in loading model")
        return None, None

    
    def schema_definition(self, input_text_list: List[str], oie_triplets_list: List[List[str]]):
        schema_definer = SchemaDefiner()
        schema_definition_few_shot_prompt_template_str = open(self.sd_template_file_path).read()
        schema_definition_few_shot_examples_str = open(self.sd_few_shot_example_file_path).read()
        schema_definition_dict_list = []

        logger.info("Running Schema Definition...")
        for idx, oie_triplets in enumerate(tqdm(oie_triplets_list)):
            schema_definition_dict = schema_definer.define_schema(
                input_text_list[idx],
                oie_triplets,
                schema_definition_few_shot_examples_str,
                schema_definition_few_shot_prompt_template_str,
            )
            schema_definition_dict_list.append(schema_definition_dict)
        logger.info("Schema Definition finished.")
        return schema_definition_dict_list


    def extract_kg_streaming(
        self,
        input_text_list: List[str],
        oie_triplets_list: List[List[Tuple[str, str, str]]],
        output_dir: Optional[str] = "output",
        output_csv: Optional[str] = None,
        iteration: int = 0,
        progress_desc: str = "KGC (streaming)",
    ) -> List[List[Tuple[str, str, str]]]:
        """
        Processes items one-by-one and saves results immediately.
        Safe to resume: it skips (global_index, iteration) already present in output_csv.
        Returns list of canonicalized triples (None entries removed).
        """
        assert len(input_text_list) == len(oie_triplets_list)

        # Paths
        if output_dir is not None:
            output_dir = _safe_make_output_dir(output_dir)  # time-stamp if exists
            iter_dir = os.path.join(output_dir, f"iter{iteration}")
            pathlib.Path(iter_dir).mkdir(parents=True, exist_ok=True)
        else:
            iter_dir = None

        if output_csv is None and output_dir is not None:
            output_csv = os.path.join(output_dir, "canon_triples.csv")

        # Resume support
        done_pairs = _read_processed_indices_from_csv(output_csv) if output_csv else set()

        # Prepare once (reuse models/templates)
        schema_definition_prompt = open(self.sd_template_file_path).read()
        schema_definition_shots = open(self.sd_few_shot_example_file_path).read()
        sc_verify_prompt = open(self.sc_template_file_path).read()

        schema_definer = SchemaDefiner()
        schema_canonicalizer = SchemaCanonicalizer(self.schema, self.sc_embedder)

        killer = GracefulKiller()
        final_results: List[List[Tuple[str, str, str]]] = [None] * len(input_text_list)

        # JSONL paths
        stage_jsonl = os.path.join(iter_dir, "result_at_each_stage.jsonl") if iter_dir else None
        audit_jsonl = os.path.join(iter_dir, "verification_audit.jsonl") if iter_dir else None
        kg_txt = os.path.join(iter_dir, "canon_kg.txt") if iter_dir else None
        progress_path = os.path.join(iter_dir, "progress.json") if iter_dir else None

        for idx in trange(len(input_text_list), desc=progress_desc):
            if killer.stop:
                # graceful stop, write a breadcrumb
                if progress_path:
                    _write_progress(progress_path, {
                        "status": "stopped",
                        "stopped_at_index": idx,
                        "iteration": iteration,
                        "timestamp": _now()
                    })
                break

            if (idx, iteration) in done_pairs:
                # Already persisted; optionally read back into memory later if needed
                continue

            src_text = input_text_list[idx]
            oie_triples = oie_triplets_list[idx]

            try:
                # --- schema definition for this single item ---
                sd_dict = schema_definer.define_schema(
                    input_text_str=src_text,
                    extracted_triplets_list=oie_triples,
                    few_shot_examples_str=schema_definition_shots,
                    prompt_template_str=schema_definition_prompt,
                )

                # --- canonicalization per triple (persist right away) ---
                canon_triples: List[Tuple[str, str, str]] = []
                audits: List[dict] = []
                for oie_triplet in oie_triples:
                    canon, _, audit = schema_canonicalizer.canonicalize(
                        input_text_str=src_text,
                        open_triplet=oie_triplet,
                        open_relation_definition_dict=sd_dict,
                        verify_prompt_template=sc_verify_prompt,
                        enrich=self.enrich_schema,
                    )
                    if canon is not None:
                        canon_triples.append(canon)
                    if audit is not None:
                        audits.append(audit)

                final_results[idx] = canon_triples

                # --- persist immediately ---
                if output_csv and canon_triples:
                    rows = [{
                        "global_index": idx,
                        "iteration": iteration,
                        "head": h,
                        "relation": r,
                        "tail": t,
                        "chunk_text": src_text
                    } for (h, r, t) in canon_triples]
                    _append_rows_to_csv(output_csv, rows)

                if stage_jsonl:
                    _append_jsonl(stage_jsonl, {
                        "index": idx,
                        "input_text": src_text,
                        "oie": oie_triples,
                        "schema_definition": sd_dict,
                        "schema_canonicalization": canon_triples,
                    })

                if audit_jsonl and audits:
                    _append_jsonl(audit_jsonl, {
                        "index": idx,
                        "audits": audits
                    })

                if kg_txt and canon_triples:
                    with open(kg_txt, "a", encoding="utf-8") as f:
                        f.write(str(canon_triples) + "\n")

                if progress_path:
                    _write_progress(progress_path, {
                        "status": "ok",
                        "last_processed_index": idx,
                        "iteration": iteration,
                        "csv_path": output_csv,
                        "timestamp": _now()
                    })

            except Exception as e:
                # Persist the error and continue with next item
                err_payload = {
                    "index": idx,
                    "error": repr(e),
                    "iteration": iteration,
                    "timestamp": _now()
                }
                if audit_jsonl:
                    _append_jsonl(audit_jsonl, {"error_event": err_payload})
                if progress_path:
                    _write_progress(progress_path, {
                        "status": "error",
                        "last_error": err_payload
                    })
                # continue to next index

        return [r for r in final_results if r is not None]
    def schema_canonicalization(self, input_text_list: List[str], oie_triplets_list: List[List[str]], 
                              schema_definition_dict_list: List[dict]):
        sc_verify_prompt_template_str = open(self.sc_template_file_path).read()
        schema_canonicalizer = SchemaCanonicalizer(
            self.schema, 
            self.sc_embedder, 
        )

        canonicalized_triplets_list = []
        canon_candidate_dict_per_entry_list = []
        audit_records_per_entry_list = []  # NEW

        for idx, input_text in enumerate(tqdm(input_text_list)):
            oie_triplets = oie_triplets_list[idx]
            canonicalized_triplets = []
            sd_dict = schema_definition_dict_list[idx]
            canon_candidate_dict_list = []
            audit_records = []  # NEW

            for oie_triplet in oie_triplets:
                canonicalized_triplet, canon_candidate_dict, audit = schema_canonicalizer.canonicalize(
                    input_text, 
                    oie_triplet, 
                    sd_dict, 
                    sc_verify_prompt_template_str, 
                    self.enrich_schema
                )
                canonicalized_triplets.append(canonicalized_triplet)
                canon_candidate_dict_list.append(canon_candidate_dict)
                if audit is not None:
                    audit_records.append(audit)

            canonicalized_triplets_list.append(canonicalized_triplets)
            canon_candidate_dict_per_entry_list.append(canon_candidate_dict_list)
            audit_records_per_entry_list.append(audit_records)  # NEW

        return canonicalized_triplets_list, canon_candidate_dict_per_entry_list, audit_records_per_entry_list

    

    def construct_refinement_hint(
        self,
        input_text_list: List[str],
        extracted_triplets_list: List[List[List[str]]],
        include_relation_example="self",
        relation_top_k=4,
    ):
        entity_hint_list = []
        relation_hint_list = []

        schema_retriever = SchemaRetriever(
            self.schema,
            self.sr_llm_name,
            self.sr_embedder,
            finetuned_e5mistral=True,
        )

        relation_example_dict = {}
        if include_relation_example == "self":
            for idx in range(len(input_text_list)):
                input_text_str = input_text_list[idx]
                extracted_triplets = extracted_triplets_list[idx]
                for triplet in extracted_triplets:
                    relation = triplet[1]
                    if relation not in relation_example_dict:
                        relation_example_dict[relation] = [{"text": input_text_str, "triplet": triplet}]
                    else:
                        relation_example_dict[relation].append({"text": input_text_str, "triplet": triplet})

        for idx in tqdm(range(len(input_text_list))):
            input_text_str = input_text_list[idx]
            extracted_triplets = extracted_triplets_list[idx]

            previous_relations = set()
            previous_entities = set()

            for triplet in extracted_triplets:
                previous_entities.add(triplet[0])
                previous_entities.add(triplet[2])
                previous_relations.add(triplet[1])

            # Obtain candidate relations
            hint_relations = list(previous_relations)
            retrieved_relations = schema_retriever.retrieve_relevant_relations(input_text_str)

            for relation in retrieved_relations:
                if len(hint_relations) >= relation_top_k:
                    break
                if relation not in hint_relations:
                    hint_relations.append(relation)

            candidate_relation_str = ""
            for relation_idx, relation in enumerate(hint_relations):
                if relation not in self.schema:
                    continue

                relation_definition = self.schema[relation]
                candidate_relation_str += f"{relation_idx+1}. {relation}: {relation_definition}\n"
                
                if include_relation_example == "self" and relation in relation_example_dict:
                    selected_example = random.choice(relation_example_dict[relation])
                    candidate_relation_str += f"""For example, {selected_example['triplet']} can be extracted from "{selected_example['text']}"\n"""

            relation_hint_list.append(candidate_relation_str)
            entity_hint_list.append(list(previous_entities))

        return entity_hint_list, relation_hint_list
    
    def extract_kg(
        self,
        input_text_list: List[str],
        oie_triplets_list: List[List[Tuple[str, str, str]]],  # STRICT (head, relation, tail)
        output_dir: Optional[str] = None,
        refinement_iterations: int = 0,
        output_csv: Optional[str] = None,
        progress_desc: str = "KG Construction",
    ) -> List[List[Tuple[str, str, str]]]:
        """
        Uses PROVIDED OIE triples (list of lists of (head, relation, tail)) for each input text.
        Runs schema_definition + schema_canonicalization, appends canonical triples to CSV incrementally,
        and writes per-iteration artifacts. Returns final non-null canonical triples.
        """
        assert len(input_text_list) == len(oie_triplets_list), \
            "input_text_list and oie_triplets_list must have the same length"

        # Prepare dirs/paths
        if output_dir is not None:
            output_dir = _safe_make_output_dir(output_dir)
            for it in range(refinement_iterations + 1):
                pathlib.Path(f"{output_dir}/iter{it}").mkdir(parents=True, exist_ok=True)

        if output_csv is None and output_dir is not None:
            output_csv = os.path.join(output_dir, "canon_triples.csv")

        total_steps = (refinement_iterations + 1) * len(input_text_list)
        pbar = tqdm(total=total_steps, desc=progress_desc)

        final_non_null: List[List[Tuple[str, str, str]]] = []

        for iteration in range(refinement_iterations + 1):
            logger.info(f"Iteration {iteration}/{refinement_iterations}")

            # optional refinement hints
            _ = self.construct_refinement_hint(
                input_text_list,
                oie_triplets_list,
                include_relation_example="self"
            )

            # schema definition based on provided OIE triples
            sd_dict_list = self.schema_definition(input_text_list, oie_triplets_list)

            # canonicalization + audits
            canon_triplets_list, _, audit_records_per_entry_list = self.schema_canonicalization(
                input_text_list,
                oie_triplets_list,
                sd_dict_list
            )

            # strip None
            non_null_triplets_list = [[t for t in triples if t is not None] for triples in canon_triplets_list]
            final_non_null = non_null_triplets_list  # keep latest

            # dynamic CSV & logs per item
            for idx, (src_text, canon_triples, audits) in enumerate(
                zip(input_text_list, non_null_triplets_list, audit_records_per_entry_list)
            ):
                # append to CSV immediately
                if output_csv:
                    rows = [{
                        "global_index": idx,
                        "iteration": iteration,
                        "head": h,
                        "relation": r,
                        "tail": t,
                        "chunk_text": src_text
                    } for (h, r, t) in canon_triples]
                    _append_rows_to_csv(output_csv, rows)

                if output_dir:
                    # append JSONL stage file
                    stage_path = f"{output_dir}/iter{iteration}/result_at_each_stage.jsonl"
                    with open(stage_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({
                            "index": idx,
                            "input_text": src_text,
                            "oie": oie_triplets_list[idx],                 # (h,r,t)
                            "schema_definition": sd_dict_list[idx],
                            "schema_canonicalization": canon_triplets_list[idx],
                        }, ensure_ascii=False) + "\n")

                    # append audits JSONL
                    audit_path = f"{output_dir}/iter{iteration}/verification_audit.jsonl"
                    with open(audit_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(audits, ensure_ascii=False) + "\n")

                    # append canon_kg.txt
                    canon_txt_path = f"{output_dir}/iter{iteration}/canon_kg.txt"
                    with open(canon_txt_path, "a", encoding="utf-8") as f:
                        f.write(str(canon_triples) + "\n")

                pbar.update(1)

        pbar.close()
        logger.info("Done.")
        return final_non_null

def main():
    logging.basicConfig(level=logging.INFO)
    E5_MISTRAL_PATH = "/home/asaha8/Adobe_phase_2/NUS_KG/edc-main/schema_trainer/e5-mistral-7b-instruct-master/trained_model"
    with open("prompts/starting_schema.json") as f:
        STARTING_SCHEMA = json.load(f)

    config = {
        "schema": STARTING_SCHEMA,
        "enrich_schema": False,
        "sd_llm_name": "",
        "sd_llm_type": "hf",
        "sc_embedder_name": E5_MISTRAL_PATH,
        "sc_embedder_type": "hf",
        "sc_llm_name": "",
        "sc_llm_type": "hf",
        "sr_embedder_name": E5_MISTRAL_PATH,
        "sr_embedder_type": "hf",
        "sr_llm_name": "",
        "sd_template_file": "prompts/sd_template.txt",
        "sd_few_shot_examples": "prompts/sd_few_shot_examples.txt",
        "sc_template_file": "prompts/sc_template.txt",
    }
    assert config["schema"], "Starting schema is empty—seed it before running."

    # df = pd.read_csv("txt_triple_hbr.csv")  # columns: chunk_text, head, relation, tail
    # df = pd.read_csv("/home/asaha8/Adobe_phase_2/Summer_25/Full_pipeline/triple_extraction/hbr_triples_with_text.csv")
    df = pd.read_csv("/home/asaha8/Adobe_phase_2/Summer_25/Full_pipeline/Relation_Canoniicalization/edc_relation_canon/txt_triple.csv")

    # df = df.head(100)

    grouped = defaultdict(list)
    texts = []
    for _, row in df.iterrows():
        src = row["chunk_text"]
        h, r, t = row["head"], row["relation"], row["tail"]
        if src not in grouped:
            texts.append(src)
        grouped[src].append((h, r, t))

    input_text_list = texts
    oie_triplets_list = [grouped[src] for src in texts]

    kg_extractor = KGExtractor(config)

    # STREAMING (persists per item; safe to resume)
    results = kg_extractor.extract_kg_streaming(
        input_text_list=input_text_list,
        oie_triplets_list=oie_triplets_list,
        output_dir="output",                      # will timestamp if exists
        output_csv="output/canon_triples.csv",
        iteration=0,
        progress_desc="KGC from DataFrame (streaming)"
    )
    print(f"Completed {len(results)} items.")


if __name__ == "__main__":
    main()
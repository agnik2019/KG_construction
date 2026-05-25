# Marketing Knowledge Graph Pipeline

A research-oriented pipeline for constructing a marketing knowledge graph from scholarly and practitioner sources. The project combines paper metadata extraction, citation network analysis, entity extraction with large language models, relation canonicalization, graph integration, and downstream knowledge-augmented experiments.

## What it does

- Downloads metadata and abstracts for top marketing journals using CrossRef
- Builds a directed citation graph and computes influential papers via PageRank, in-degree, and betweenness
- Extracts marketing entities from HBR-style reports and academic abstracts using LLaMA 3 prompts
- Generates candidate subject-predicate-object triples from extracted entities
- Canonicalizes relations and aligns disparate relation phrasing into a more consistent schema
- Integrates and completes knowledge graph data for downstream experiments
- Supports multimodal KG experiments for publishable-style research use cases

## Quick start

1. Set your Hugging Face token:

```bash
export HF_TOKEN="<your-hf-token>"
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the pipeline in order:

```bash
python Step_1_Paper_Extraction/code/papers_top_journal.py
python Step_1_Paper_Extraction/code/citation_graph.py
python Step_2_Entity_Extraction/extract_entities_hbr.py
python Step_2_Entity_Extraction/extract_entities_llama3_abstracts.py
python Step_3_Triple_Extraction/sac_style_triples.py
python step_4_relation-canonicalization/main_hbr_rel_canon.py
python Step_5_graph-integration/kg_completion_2.py
python Step_5_graph-integration/kg_completion_amef.py
python Step_6_Downstream-utility/run_markkg_publishable_experiments.py
```

> Note: Many scripts currently assume specific local dataset paths and GPU devices. Review the source file paths and device settings before running.

## File and folder descriptions

### Step_1_Paper_Extraction/
- `code/papers_top_journal.py`: downloads paper metadata from CrossRef for the top four marketing journals and saves results to `top_marketing_journals_papers.json`.
- `code/citation_graph.py`: reads the saved paper metadata, fetches forward/backward citations from OpenCitations and CrossRef, builds a directed citation graph, and exports analysis results to `citation_network_results.json` and `citation_graph.pkl`.
- `code/citation_graph_analysis.ipynb`: notebook for interactive citation network exploration and visualization.
- `output/top_marketing_journals_papers.json`: example output containing paper metadata prepared for later stages.

### Step_2_Entity_Extraction/
- `extract_entities_hbr.py`: extracts structured marketing entities from HBR-style report text using prompt-based LLaMA 3 generation and a custom ontology.
- `extract_entities_llama3_abstracts.py`: extracts entities from academic abstracts by cleaning XML-marked abstract text and using LLaMA 3 to identify relevant marketing terms.
- `semantic_filtered_marketing_ontology.json`: ontology file used to guide entity extraction and structure candidate labels.
- `top_marketing_journals_papers.json`: reused dataset from Step 1 for abstract extraction experiments.

### Step_3_Triple_Extraction/
- `sac_style_triples.py`: generates candidate subject-relation-object triples in SAC-style format from extracted entities and text inputs; intended to produce a raw triple corpus for later canonicalization.

### step_4_relation-canonicalization/
- `main_hbr_rel_canon.py`: performs relation normalization and schema alignment. It uses custom embedding/retrieval utilities, handles progress tracking, and writes canonicalized triples for graph integration.

### Step_5_graph-integration/
- `kg_completion_2.py`: integrates extracted triples into a knowledge graph and performs KG completion workflows.
- `kg_completion_amef.py`: alternate KG completion experiment variant, likely focused on a different graph alignment or evaluation method.

### step_6_Downstream-utility/
- `run_markkg_publishable_experiments.py`: runs downstream multimodal KG experiments, including text+image baselines and KG-enhanced models (TransE, RotatE, DistMult) for tasks such as Kickstarter success prediction.

## Requirements

Use Python 3.8+ and install the packages in `requirements.txt`. Key dependencies include:

- pandas
- numpy
- requests
- tqdm
- networkx
- transformers
- torch
- sentence-transformers
- scikit-learn
- pillow
- torchvision
- pykeen

## Important notes

- This repository contains research code with path-specific assumptions. Many scripts use absolute dataset locations and GPU device indexes.
- `HF_TOKEN` is required for scripts that load LLaMA 3 or other Hugging Face models.
- Review each script before execution and update paths such as local text corpora, ontology CSVs, and model caches.
- The pipeline is intended for experimentation and may require adaptation for production use.

## Output examples

- `top_marketing_journals_papers.json`: paper metadata including titles, authors, abstracts, and citation counts.
- `citation_network_results.json`: citation graph structure and top influential papers.
- `citation_graph.pkl`: serialized NetworkX citation graph.
- `entities_extracted_from_hbr_reports.csv`: HBR entity extraction output.
- `entities_extracted_from_abstracts_2.csv`: abstract entity extraction output.
- `sac_style_triples.csv`: candidate triple corpus.
- downstream MarkKG experiment logs and result caches from `run_markkg_publishable_experiments.py`.

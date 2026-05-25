# Marketing Knowledge Graph Pipeline

A compact research pipeline for building a marketing knowledge graph from academic and practitioner sources.

## What it does

- fetches marketing paper metadata from CrossRef
- builds a citation network and identifies influential papers
- extracts marketing entities from abstracts and HBR-style text using LLaMA 3
- generates candidate triples and canonicalizes relations
- integrates and completes the graph across theory/practice data
- supports downstream multimodal KG experiments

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

## Requirements

Use Python 3.8+ and install:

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

## Important notes

- This is research code with local path assumptions; inspect scripts before running.
- `HF_TOKEN` must be set in your environment instead of hardcoding tokens.
- Many scripts assume GPU-enabled PyTorch and local datasets.

## Folder layout

- `Step_1_Paper_Extraction/` — paper metadata and citation graph
- `Step_2_Entity_Extraction/` — entity extraction from abstracts and reports
- `Step_3_Triple_Extraction/` — triple generation and extraction
- `step_4_relation-canonicalization/` — relation normalization
- `Step_5_graph-integration/` — KG alignment and completion
- `Step_6_Downstream-utility/` — downstream KG experiments

## Output examples

- `top_marketing_journals_papers.json`
- `citation_network_results.json`
- extracted entity CSV files
- `sac_style_triples.csv`
- MarkKG integration outputs

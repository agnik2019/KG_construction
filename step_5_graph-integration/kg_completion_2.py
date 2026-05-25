
# %% MarkKG AMEF + bidirectional open-universe KG completion
# Updated to match the paper protocol in Section "KG Integration" and
# "Bidirectional Cross-Source KG Completion".
# Last updated: 2026-05-19

import os, re, json, math, random, difflib
from pathlib import Path
from collections import defaultdict, Counter
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

try:
    from caas_jupyter_tools import display_dataframe_to_user
except Exception:
    def display_dataframe_to_user(name, df):  # fallback outside ChatGPT/Jupyter
        pass

# ---------------- Reproducibility ----------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ---------------- Paths: keep your original notebook settings ----------------
ROOT = Path("/home/asaha8/Adobe_phase_2/Summer_25/Full_pipeline/Graph_completion_EA")
# A_SRC = ROOT / "abstract_final.csv"   # TheoryKG / scholarly abstracts
# H_SRC = ROOT / "hbr_final.csv"        # PracticeKG / practitioner/HBR sources
A_SRC = ROOT / "triples_abstract.csv"   # TheoryKG / scholarly abstracts
H_SRC = ROOT / "triples_hbr.csv"        # PracticeKG / practitioner/HBR sources

OUT_DIR = ROOT / "amef_open_universe_outputs_2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- Paper settings ----------------
LAMBDA_ALIGN = 0.65
ALIGN_LEX_WEIGHT = 1.0 - LAMBDA_ALIGN

ALPHA_COS = 0.80
BETA_AA = 0.10
GAMMA_FJ = 0.10

K_VALUES = [50, 100, "all"]

# Alignment thresholds can be tuned, but the scoring formula matches the paper.
ENTITY_ALIGN_HI = 0.88
ENTITY_ALIGN_LO = 0.82
REL_ALIGN_HI = 0.90
REL_ALIGN_LO = 0.82

# Expansion/filter settings.
EXPAND_TOPN_STAGE1 = 2000
EXPAND_TOPN_STAGE2 = 3000
EXPAND_MIN_SCORE = 0.35

OUT = {
    "A_clean": OUT_DIR / "theorykg_cleaned.csv",
    "H_clean": OUT_DIR / "practicekg_cleaned.csv",
    "entity_align_H_to_A": OUT_DIR / "align_entities_practice_to_theory.csv",
    "entity_align_A_to_H": OUT_DIR / "align_entities_theory_to_practice.csv",
    "rel_align_H_to_A": OUT_DIR / "align_relations_practice_to_theory.csv",
    "rel_align_A_to_H": OUT_DIR / "align_relations_theory_to_practice.csv",
    "merged_stage0": OUT_DIR / "markkg_stage0_align_merge.csv",
    "added_stage1": OUT_DIR / "markkg_added_edges_stage1.csv",
    "merged_stage1": OUT_DIR / "markkg_stage1_after_expand.csv",
    "added_stage2": OUT_DIR / "markkg_added_edges_stage2.csv",
    "merged_stage2": OUT_DIR / "markkg_stage2_after_expand.csv",
    "candidate_edges_for_llm_filter": OUT_DIR / "candidate_edges_for_llm_filter.csv",
    "bidirectional_summary": OUT_DIR / "bidirectional_completion_summary.csv",
    "bidirectional_rows": OUT_DIR / "bidirectional_completion_rows.csv",
    "retrieval_only_coverage": OUT_DIR / "strict_topk_retrieval_only_coverage.csv",
    "metrics_json": OUT_DIR / "amef_metrics.json",
}

print("Output directory:", OUT_DIR)

# ---------------- IO and cleaning ----------------
def read_triples_csv(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")

    lower_cols = {c.lower().strip(): c for c in df.columns}
    candidates = {
        "head": ["head", "subject", "head_node", "head node", "source"],
        "relation": ["relation", "predicate", "rel", "edge", "relation_label"],
        "tail": ["tail", "object", "tail_node", "tail node", "target"],
    }

    colmap = {}
    for target, options in candidates.items():
        for option in options:
            if option in lower_cols:
                colmap[target] = lower_cols[option]
                break

    missing = [x for x in ["head", "relation", "tail"] if x not in colmap]
    if missing:
        raise ValueError(f"Missing required columns {missing} in {path}. Found columns: {list(df.columns)}")

    out = df[[colmap["head"], colmap["relation"], colmap["tail"]]].copy()
    out.columns = ["head", "relation", "tail"]
    return out

def normalize_text(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x)
    s = re.sub(r"(\\n|/n|\n|\r)+", " ", s)
    s = s.strip().strip('"\''"”’“‘")
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def is_placeholder(s: str) -> bool:
    t = re.sub(r"[\s_]+", "", str(s).lower())
    junk = {
        "head", "tail", "object", "subject", "predicate", "relation", "node", "value",
        "headnode", "tailnode", "headnode,relation,tailnode", "headnodepredicatetailnode",
    }
    return t in junk or t == ""

def is_numeric_like(s: str) -> bool:
    s = str(s).strip()
    return bool(re.fullmatch(r"[\d,.\-+%$:/ ]+", s))

def normalize_relation(r: str) -> str:
    r0 = normalize_text(r)
    key = re.sub(r"[^a-z0-9]+", "", r0.lower())

    rel_map = {
        "isa": "IsA",
        "instanceof": "InstanceOf",
        "partof": "PartOf",
        "hasa": "HasA",
        "madeof": "MadeOf",
        "usedfor": "UsedFor",
        "capableof": "CapableOf",
        "causes": "Causes",
        "causesdesire": "CausesDesire",
        "leadsto": "LeadsTo",
        "motivatedbygoal": "MotivatedByGoal",
        "hasprerequisite": "HasPrerequisite",
        "hassubevent": "HasSubevent",
        "hasfirstsubevent": "HasFirstSubevent",
        "haslastsubevent": "HasLastSubevent",
        "hasproperty": "HasProperty",
        "atlocation": "AtLocation",
        "locatednear": "LocatedNear",
        "distinctfrom": "DistinctFrom",
        "similarto": "SimilarTo",
        "synonym": "Synonym",
        "antonym": "Antonym",
        "definedas": "DefinedAs",
        "relatedto": "RelatedTo",
        "entails": "Entails",
        "desires": "Desires",
        "createdby": "CreatedBy",
        "ownedby": "OwnedBy",
        "collaborateswith": "CollaboratesWith",
        "hascontext": "HasContext",
    }
    if key in rel_map:
        return rel_map[key]

    # Preserve readable custom relations while removing punctuation drift.
    toks = re.findall(r"[A-Za-z0-9]+", r0)
    if not toks:
        return r0
    return "".join(t[:1].upper() + t[1:] for t in toks)

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ["head", "relation", "tail"]:
        out[c] = out[c].map(normalize_text)

    out["relation"] = out["relation"].map(normalize_relation)

    for c in ["head", "relation", "tail"]:
        out = out[~out[c].map(is_placeholder)]

    out = out[~out["head"].map(is_numeric_like)]
    out = out[~out["tail"].map(is_numeric_like)]
    out = out[out["head"].str.lower() != out["tail"].str.lower()]
    out = out.drop_duplicates(subset=["head", "relation", "tail"]).reset_index(drop=True)
    return out

dfa_raw = read_triples_csv(A_SRC)
dfh_raw = read_triples_csv(H_SRC)

dfa = clean_df(dfa_raw)  # TheoryKG
dfh = clean_df(dfh_raw)  # PracticeKG

dfa.to_csv(OUT["A_clean"], index=False)
dfh.to_csv(OUT["H_clean"], index=False)

print(f"TheoryKG cleaned triples:  {len(dfa):,}")
print(f"PracticeKG cleaned triples: {len(dfh):,}")

# ---------------- Graph utilities ----------------
_STOP = set("a an the and of for to in on with by at from as into about over after before between under within without across around near per via".split())
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

def name_tokens(s: str) -> set:
    toks = [t.lower() for t in _TOKEN_RE.findall(str(s))]
    return set(t for t in toks if len(t) >= 3 and t not in _STOP)

def norm_text(s: str) -> str:
    return " ".join(sorted(name_tokens(s)))

def token_jaccard(a: str, b: str) -> float:
    A, B = name_tokens(a), name_tokens(b)
    if not A and not B:
        return 0.0
    return len(A & B) / max(1, len(A | B))

def token_sort_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm_text(a), norm_text(b)).ratio()

def acronym_of(s: str) -> str:
    return "".join(t[0] for t in re.findall(r"[A-Za-z]+", str(s)) if t)

def acronym_bonus(a: str, b: str) -> float:
    aa, bb = acronym_of(a).lower(), acronym_of(b).lower()
    if len(aa) >= 2 and aa == bb:
        return 0.10
    return 0.0

def lexical_overlap(a: str, b: str) -> float:
    # This is the Lex(e_A, e_H) term in the paper.
    tsr = token_sort_ratio(a, b)
    jac = token_jaccard(a, b)
    acr = acronym_bonus(a, b)
    return max(0.0, min(1.0, 0.65 * tsr + 0.35 * jac + acr))

def build_neighbors(df: pd.DataFrame):
    directed = defaultdict(lambda: defaultdict(set))
    undirected = defaultdict(set)

    for _, row in df.iterrows():
        h, r, t = row["head"], row["relation"], row["tail"]
        directed[h][("out", r)].add(t)
        directed[t][("in", r)].add(h)
        undirected[h].add(t)
        undirected[t].add(h)

    return directed, undirected

def relation_degrees(df: pd.DataFrame):
    if len(df) == 0:
        return {}, {}, {}, {}

    out_counts = df.groupby(["relation", "head"])["tail"].nunique().reset_index(name="outdeg")
    in_counts = df.groupby(["relation", "tail"])["head"].nunique().reset_index(name="indeg")
    avg_out = out_counts.groupby("relation")["outdeg"].mean().to_dict()
    avg_in = in_counts.groupby("relation")["indeg"].mean().to_dict()
    rels = set(df["relation"])

    # More functional relations get larger weights.
    func_out = {r: 1.0 / (1.0 + avg_out.get(r, 0.0)) for r in rels}
    func_in = {r: 1.0 / (1.0 + avg_in.get(r, 0.0)) for r in rels}
    return avg_out, avg_in, func_out, func_in

def entity_text(e: str, neigh) -> str:
    parts = [str(e)]
    for (direction, relation), nbrs in neigh.get(e, {}).items():
        parts.append(direction)
        parts.append(relation)
        parts.extend(list(nbrs)[:25])
    return " ".join(parts)

# ---------------- Embeddings over both KGs ----------------
entitiesA = sorted(set(pd.unique(pd.concat([dfa["head"], dfa["tail"]], ignore_index=True))))
entitiesH = sorted(set(pd.unique(pd.concat([dfh["head"], dfh["tail"]], ignore_index=True))))

neighA, undirA = build_neighbors(dfa)
neighH, undirH = build_neighbors(dfh)

ALL_ENTITIES = [("A", e) for e in entitiesA] + [("H", e) for e in entitiesH]
ALL_TEXTS = [entity_text(e, neighA) for e in entitiesA] + [entity_text(e, neighH) for e in entitiesH]

tfidf = TfidfVectorizer(min_df=1, ngram_range=(1, 2), max_features=200000)
X = normalize(tfidf.fit_transform(ALL_TEXTS), norm="l2", axis=1)

idxA = {e: i for i, e in enumerate(entitiesA)}
idxH = {e: i + len(entitiesA) for i, e in enumerate(entitiesH)}

def cosine_by_side(side1: str, e1: str, side2: str, e2: str) -> float:
    i = idxA.get(e1) if side1 == "A" else idxH.get(e1)
    j = idxA.get(e2) if side2 == "A" else idxH.get(e2)
    if i is None or j is None:
        return 0.0
    val = X[i].dot(X[j].T)
    return float(val.toarray()[0][0] if hasattr(val, "toarray") else val)

# ---------------- Align ----------------
def build_blocks(names):
    blocks = defaultdict(set)
    for i, s in enumerate(names):
        toks = list(name_tokens(s))
        for t in toks:
            blocks[t].add(i)
        sorted_toks = sorted(toks)
        for j in range(len(sorted_toks) - 1):
            blocks[f"{sorted_toks[j]} {sorted_toks[j + 1]}"].add(i)
    return blocks

def candidate_indices(query_name, target_blocks, k_cap=400):
    counts = Counter()
    toks = sorted(name_tokens(query_name))

    for t in toks:
        for j in target_blocks.get(t, []):
            counts[j] += 2

    for i in range(len(toks) - 1):
        bg = f"{toks[i]} {toks[i + 1]}"
        for j in target_blocks.get(bg, []):
            counts[j] += 3

    # Fallback for entities with no shared blocks: allow a limited lexical scan.
    if not counts:
        return []
    return [j for j, _ in counts.most_common(k_cap)]

def align_entities(source_entities, target_entities, source_side, target_side,
                   hi=ENTITY_ALIGN_HI, lo=ENTITY_ALIGN_LO, topk=8) -> pd.DataFrame:
    target_blocks = build_blocks(target_entities)
    matches = []

    for si, s in enumerate(source_entities):
        cand_idx = candidate_indices(s, target_blocks, k_cap=400)

        # Fallback: if no block candidates, compare against all targets for short lists.
        if not cand_idx and len(target_entities) <= 5000:
            cand_idx = list(range(len(target_entities)))

        scored = []
        for tj in cand_idx:
            t = target_entities[tj]
            cos = cosine_by_side(source_side, s, target_side, t)
            lex = lexical_overlap(s, t)
            score = LAMBDA_ALIGN * cos + ALIGN_LEX_WEIGHT * lex
            if score >= lo:
                label = "exact" if score >= hi else "close"
                scored.append({
                    "source": s,
                    "target": t,
                    "source_idx": si,
                    "target_idx": tj,
                    "score": score,
                    "cosine": cos,
                    "lexical": lex,
                    "label": label,
                })

        scored.sort(key=lambda x: x["score"], reverse=True)
        matches.extend(scored[:topk])

    # Greedy one-to-one matching to avoid collapsing many concepts to one target.
    matches = sorted(matches, key=lambda x: x["score"], reverse=True)
    used_source, used_target, final = set(), set(), []
    for m in matches:
        if m["source"] in used_source or m["target"] in used_target:
            continue
        final.append(m)
        used_source.add(m["source"])
        used_target.add(m["target"])

    return pd.DataFrame(final)

def align_relations(source_rels, target_rels, hi=REL_ALIGN_HI, lo=REL_ALIGN_LO) -> pd.DataFrame:
    rows = []
    for src in sorted(source_rels):
        best = None
        for dst in sorted(target_rels):
            # Relation names are usually short; lexical overlap is the most stable signal.
            lex = lexical_overlap(src, dst)
            seq = difflib.SequenceMatcher(None, src.lower(), dst.lower()).ratio()
            score = 0.65 * seq + 0.35 * lex
            if best is None or score > best["score"]:
                best = {
                    "source": src,
                    "target": dst,
                    "score": score,
                    "string_similarity": seq,
                    "lexical": lex,
                    "label": "exact" if score >= hi else ("close" if score >= lo else "none"),
                }
        if best and best["label"] != "none":
            rows.append(best)
    return pd.DataFrame(rows)

ent_H_to_A = align_entities(entitiesH, entitiesA, "H", "A")
ent_A_to_H = align_entities(entitiesA, entitiesH, "A", "H")
rel_H_to_A = align_relations(set(dfh["relation"]), set(dfa["relation"]))
rel_A_to_H = align_relations(set(dfa["relation"]), set(dfh["relation"]))

ent_H_to_A.to_csv(OUT["entity_align_H_to_A"], index=False)
ent_A_to_H.to_csv(OUT["entity_align_A_to_H"], index=False)
rel_H_to_A.to_csv(OUT["rel_align_H_to_A"], index=False)
rel_A_to_H.to_csv(OUT["rel_align_A_to_H"], index=False)

print(f"Entity alignments Practice→Theory: {len(ent_H_to_A):,}")
print(f"Entity alignments Theory→Practice: {len(ent_A_to_H):,}")
print(f"Relation alignments Practice→Theory: {len(rel_H_to_A):,}")
print(f"Relation alignments Theory→Practice: {len(rel_A_to_H):,}")

# ---------------- Merge helpers ----------------
def mapping_from_alignment(df_align: pd.DataFrame) -> dict:
    if df_align is None or len(df_align) == 0:
        return {}
    keep = df_align[df_align["label"].isin(["exact", "close"])]
    return dict(zip(keep["source"], keep["target"]))

def relation_mapping_from_alignment(df_align: pd.DataFrame) -> dict:
    if df_align is None or len(df_align) == 0:
        return {}
    keep = df_align[df_align["label"].isin(["exact", "close"])]
    return dict(zip(keep["source"], keep["target"]))

map_H_to_A = mapping_from_alignment(ent_H_to_A)
map_A_to_H = mapping_from_alignment(ent_A_to_H)
relmap_H_to_A = relation_mapping_from_alignment(rel_H_to_A)
relmap_A_to_H = relation_mapping_from_alignment(rel_A_to_H)

def remap_edges(df: pd.DataFrame, ent_map: dict, rel_map: dict) -> pd.DataFrame:
    out = df.copy()
    out["head"] = out["head"].map(lambda x: ent_map.get(x, x))
    out["tail"] = out["tail"].map(lambda x: ent_map.get(x, x))
    out["relation"] = out["relation"].map(lambda x: rel_map.get(x, x))
    return out.drop_duplicates(subset=["head", "relation", "tail"]).reset_index(drop=True)

dfh_in_A = remap_edges(dfh, map_H_to_A, relmap_H_to_A)
dfa_in_H = remap_edges(dfa, map_A_to_H, relmap_A_to_H)

merged0 = pd.concat([dfa, dfh_in_A], ignore_index=True)
merged0 = merged0.drop_duplicates(subset=["head", "relation", "tail"]).reset_index(drop=True)
merged0.to_csv(OUT["merged_stage0"], index=False)

print(f"Stage-0 MarkKG triples after Align+Merge: {len(merged0):,}")

# ---------------- Completion scoring ----------------
def make_faceted_jaccard(target_df: pd.DataFrame):
    neigh, undir = build_neighbors(target_df)
    entities = sorted(set(pd.unique(pd.concat([target_df["head"], target_df["tail"]], ignore_index=True))))
    name_tok = {e: name_tokens(e) for e in entities}

    _, _, func_out, func_in = relation_degrees(target_df)
    all_facets = []
    for r, w in func_out.items():
        all_facets.append(("out", r, w))
    for r, w in func_in.items():
        all_facets.append(("in", r, w))
    all_facets.sort(key=lambda x: x[2], reverse=True)
    selected = all_facets[:12]

    weights = {("name_tokens", "*"): 0.5}
    denom = sum(w for _, _, w in selected) or 1.0
    for d, r, w in selected:
        weights[(d, r)] = 0.5 * (w / denom)
    selected_keys = set((d, r) for d, r, _ in selected)

    def facets(e: str):
        out = {("name_tokens", "*"): name_tok.get(e, name_tokens(e))}
        for (d, r), nbrs in neigh.get(e, {}).items():
            if (d, r) in selected_keys:
                out[(d, r)] = set(nbrs)
        return out

    def fj(e1: str, e2: str) -> float:
        f1, f2 = facets(e1), facets(e2)
        active = []
        for key, w in weights.items():
            s1, s2 = f1.get(key, set()), f2.get(key, set())
            if s1 or s2:
                active.append((key, w, s1, s2))
        if not active:
            return 0.0

        num = den = 0.0
        for _, w, s1, s2 in active:
            den += w
            num += w * (len(s1 & s2) / max(1, len(s1 | s2)))
        return num / den if den > 0 else 0.0

    return fj, undir

def make_completion_scorer(target_df: pd.DataFrame, target_side: str):
    fj_func, undir = make_faceted_jaccard(target_df)

    # Add all target-side entities to an index. Some query heads/tails may be mapped names,
    # so cosine has a lexical fallback if the entity was unseen in the original embedding space.
    def cosine_entity(h: str, c: str) -> float:
        if target_side == "A":
            val = cosine_by_side("A", h, "A", c)
        else:
            val = cosine_by_side("H", h, "H", c)

        if val == 0.0:
            # Fallback keeps the semantic term defined for globally added held-out tails.
            val = lexical_overlap(h, c)
        return val

    def adamic_adar(h: str, c: str) -> float:
        common = undir.get(h, set()) & undir.get(c, set())
        if not common:
            return 0.0
        score = 0.0
        for z in common:
            deg = len(undir.get(z, set()))
            if deg > 1:
                score += 1.0 / math.log(deg + 1.0)
        # Normalize to [0,1) to keep scale compatible with cosine/FJ.
        return score / (1.0 + score)

    def score(h: str, r: str, c: str) -> float:
        cos = cosine_entity(h, c)
        aa = adamic_adar(h, c)
        fj = fj_func(h, c)
        return ALPHA_COS * cos + BETA_AA * aa + GAMMA_FJ * fj

    return score

def key_series(df: pd.DataFrame) -> pd.Series:
    return df[["head", "relation", "tail"]].astype(str).agg("||".join, axis=1)

def build_open_universe_candidates(target_df: pd.DataFrame, eval_df: pd.DataFrame) -> dict:
    """
    Relation-compatible open universe.

    Important: this includes all held-out true tails globally by relation, so K=all
    can measure ranking under full coverage, but the true tail is never appended
    for an individual query.
    """
    candidates = defaultdict(set)

    for r, sub in target_df.groupby("relation"):
        candidates[r].update(sub["tail"].dropna().astype(str).tolist())

    for r, sub in eval_df.groupby("relation"):
        candidates[r].update(sub["tail"].dropna().astype(str).tolist())

    return {r: sorted(v) for r, v in candidates.items()}

def prepare_eval_rows(source_mapped: pd.DataFrame, target_df: pd.DataFrame) -> pd.DataFrame:
    """
    Evaluate only cross-source triples missing from the target graph, with relations
    that exist in the target graph. This makes the task completion/recovery rather
    than re-ranking already-observed target triples.
    """
    target_keys = set(key_series(target_df))
    out = source_mapped.copy()
    out["key"] = key_series(out)

    target_rels = set(target_df["relation"])
    out = out[
        (~out["key"].isin(target_keys)) &
        (out["relation"].isin(target_rels))
    ].copy()

    # Keep valid entities after mapping.
    out = out[~out["head"].map(is_placeholder)]
    out = out[~out["tail"].map(is_placeholder)]
    out = out.drop_duplicates(subset=["head", "relation", "tail"]).reset_index(drop=True)
    return out[["head", "relation", "tail"]]

def evaluate_direction(direction_name: str,
                       source_mapped: pd.DataFrame,
                       target_df: pd.DataFrame,
                       target_side: str,
                       k_values=K_VALUES):
    eval_df = prepare_eval_rows(source_mapped, target_df)
    scorer = make_completion_scorer(target_df, target_side)
    candidates_by_rel = build_open_universe_candidates(target_df, eval_df)

    summary_rows = []
    detailed_rows = []

    for K in k_values:
        n_queries = 0
        n_covered = 0
        ranks = []
        hits10 = []
        reciprocal = []
        candidate_counts = []

        for _, row in eval_df.iterrows():
            h, r, t_true = row["head"], row["relation"], row["tail"]
            candidates = [c for c in candidates_by_rel.get(r, []) if c != h]
            if not candidates:
                continue

            scored = [(c, scorer(h, r, c)) for c in candidates]
            scored.sort(key=lambda x: x[1], reverse=True)

            if K == "all":
                retained = scored
            else:
                retained = scored[:int(K)]

            n_queries += 1
            candidate_counts.append(len(retained))
            retained_entities = [c for c, _ in retained]
            covered = t_true in retained_entities

            rank = None
            if covered:
                n_covered += 1
                rank = retained_entities.index(t_true) + 1
                ranks.append(rank)
                hits10.append(1.0 if rank <= 10 else 0.0)
                reciprocal.append(1.0 / rank)

            top10 = retained[:10]
            detailed_rows.append({
                "direction": direction_name,
                "K": K,
                "head": h,
                "relation": r,
                "tail_true": t_true,
                "covered": int(covered),
                "rank": rank,
                "hits@10": (1.0 if (rank is not None and rank <= 10) else np.nan),
                "mrr": (1.0 / rank if rank is not None else np.nan),
                "num_candidates": len(retained),
                "top10_predictions": " || ".join([c for c, _ in top10]),
                "top10_scores": " || ".join([f"{s:.4f}" for _, s in top10]),
            })

        coverage = n_covered / n_queries if n_queries else 0.0
        summary_rows.append({
            "direction": direction_name,
            "K": K,
            "queries": n_queries,
            "covered_queries": n_covered,
            "coverage": coverage,
            "hits@10": float(np.mean(hits10)) if hits10 else 0.0,
            "mrr": float(np.mean(reciprocal)) if reciprocal else 0.0,
            "mean_rank": float(np.mean(ranks)) if ranks else np.nan,
            "avg_candidates": float(np.mean(candidate_counts)) if candidate_counts else 0.0,
        })

    return pd.DataFrame(summary_rows), pd.DataFrame(detailed_rows), eval_df

# ---------------- Bidirectional evaluation ----------------
summary_PT, rows_PT, eval_PT = evaluate_direction(
    direction_name="Practice→Theory",
    source_mapped=dfh_in_A,
    target_df=dfa,
    target_side="A",
    k_values=K_VALUES,
)

summary_TP, rows_TP, eval_TP = evaluate_direction(
    direction_name="Theory→Practice",
    source_mapped=dfa_in_H,
    target_df=dfh,
    target_side="H",
    k_values=K_VALUES,
)

bidirectional_summary = pd.concat([summary_PT, summary_TP], ignore_index=True)
bidirectional_rows = pd.concat([rows_PT, rows_TP], ignore_index=True)

bidirectional_summary.to_csv(OUT["bidirectional_summary"], index=False)
bidirectional_rows.to_csv(OUT["bidirectional_rows"], index=False)

display_dataframe_to_user("Bidirectional open-universe completion summary", bidirectional_summary)
print("\nBidirectional open-universe completion summary")
print(bidirectional_summary.to_string(index=False))

# ---------------- Strict top-K retrieval-only diagnostic ----------------
def retrieval_only_coverage(direction_name: str,
                            source_mapped: pd.DataFrame,
                            target_df: pd.DataFrame,
                            target_side: str,
                            k_values=(50, 100)):
    """
    Diagnostic only: no global held-out-tail universe.
    This estimates how often a strict retrieval-only candidate pool contains the true tail.
    """
    eval_df = prepare_eval_rows(source_mapped, target_df)
    scorer = make_completion_scorer(target_df, target_side)

    # No held-out tails are added here.
    target_candidates = defaultdict(set)
    for r, sub in target_df.groupby("relation"):
        target_candidates[r].update(sub["tail"].dropna().astype(str).tolist())

    rows = []
    for K in k_values:
        n = covered = 0
        for _, row in eval_df.iterrows():
            h, r, t = row["head"], row["relation"], row["tail"]
            candidates = [c for c in target_candidates.get(r, []) if c != h]
            if not candidates:
                continue
            scored = [(c, scorer(h, r, c)) for c in candidates]
            scored.sort(key=lambda x: x[1], reverse=True)
            pool = [c for c, _ in scored[:int(K)]]
            n += 1
            covered += int(t in pool)

        rows.append({
            "direction": direction_name,
            "K": K,
            "queries": n,
            "covered_queries": covered,
            "retrieval_only_coverage": covered / n if n else 0.0,
        })
    return pd.DataFrame(rows)

retrieval_diag = pd.concat([
    retrieval_only_coverage("Practice→Theory", dfh_in_A, dfa, "A", (50, 100)),
    retrieval_only_coverage("Theory→Practice", dfa_in_H, dfh, "H", (50, 100)),
], ignore_index=True)

retrieval_diag.to_csv(OUT["retrieval_only_coverage"], index=False)
display_dataframe_to_user("Strict top-K retrieval-only coverage diagnostic", retrieval_diag)

print("\nStrict top-K retrieval-only diagnostic")
print(retrieval_diag.to_string(index=False))

# ---------------- Expand + Filter ----------------
def propose_edges_for_expansion(graph_df: pd.DataFrame, topn: int, min_score: float) -> pd.DataFrame:
    """
    Expand stage: propose high-scoring missing links inside the merged graph.
    This follows the same score used in the paper, with the merged graph as evidence.
    """
    scorer = make_completion_scorer(graph_df, target_side="A")

    existing = set(key_series(graph_df))
    candidates_by_rel = defaultdict(set)
    heads_by_rel = defaultdict(set)

    for _, row in graph_df.iterrows():
        heads_by_rel[row["relation"]].add(row["head"])
        candidates_by_rel[row["relation"]].add(row["tail"])

    rows = []
    for r in sorted(candidates_by_rel):
        heads = sorted(heads_by_rel[r])
        tails = sorted(candidates_by_rel[r])

        for h in heads:
            scored = []
            for c in tails:
                if c == h:
                    continue
                key = f"{h}||{r}||{c}"
                if key in existing:
                    continue
                s = scorer(h, r, c)
                if s >= min_score:
                    scored.append((h, r, c, s))
            scored.sort(key=lambda x: x[3], reverse=True)
            # Keep a limited number per query to avoid very dense graph expansion.
            rows.extend(scored[:10])

    out = pd.DataFrame(rows, columns=["head", "relation", "tail", "score"])
    if len(out):
        out = out.sort_values("score", ascending=False).head(topn).reset_index(drop=True)
    return out

def apply_llm_plausibility_filter(candidate_df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """
    Filter stage.

    If you already have an external LLM-judge file, place it at:
        OUT_DIR / 'llm_plausibility_labels.csv'

    Expected columns:
        head, relation, tail, plausible
    where plausible is 1/true/yes for accepted triples.

    If the file is not present, this function saves candidates for LLM checking and
    returns a score-thresholded candidate set. This keeps the notebook executable
    without making undocumented API calls.
    """
    label_path = OUT_DIR / "llm_plausibility_labels.csv"
    candidate_df.to_csv(out_path, index=False)

    if label_path.exists():
        labels = pd.read_csv(label_path)
        labels["plausible_norm"] = labels["plausible"].astype(str).str.lower().isin(["1", "true", "yes", "y"])
        keep = labels[labels["plausible_norm"]][["head", "relation", "tail"]].drop_duplicates()
        filtered = candidate_df.merge(keep, on=["head", "relation", "tail"], how="inner")
        return filtered.sort_values("score", ascending=False).reset_index(drop=True)

    print(f"No external LLM plausibility file found at {label_path}")
    print(f"Saved candidates for LLM filtering to: {out_path}")
    print("Using score-thresholded candidates as an executable fallback.")
    return candidate_df[candidate_df["score"] >= EXPAND_MIN_SCORE].copy().reset_index(drop=True)

# Stage 1 expansion
candidate_stage1 = propose_edges_for_expansion(merged0, topn=EXPAND_TOPN_STAGE1, min_score=EXPAND_MIN_SCORE)
added_stage1 = apply_llm_plausibility_filter(candidate_stage1, OUT["candidate_edges_for_llm_filter"])
added_stage1.to_csv(OUT["added_stage1"], index=False)

merged1 = pd.concat([merged0, added_stage1[["head", "relation", "tail"]]], ignore_index=True)
merged1 = merged1.drop_duplicates(subset=["head", "relation", "tail"]).reset_index(drop=True)
merged1.to_csv(OUT["merged_stage1"], index=False)

# Stage 2 expansion after graph refresh
candidate_stage2 = propose_edges_for_expansion(merged1, topn=EXPAND_TOPN_STAGE2, min_score=EXPAND_MIN_SCORE)
added_stage2 = apply_llm_plausibility_filter(candidate_stage2, OUT_DIR / "candidate_edges_for_llm_filter_stage2.csv")
added_stage2.to_csv(OUT["added_stage2"], index=False)

merged2 = pd.concat([merged1, added_stage2[["head", "relation", "tail"]]], ignore_index=True)
merged2 = merged2.drop_duplicates(subset=["head", "relation", "tail"]).reset_index(drop=True)
merged2.to_csv(OUT["merged_stage2"], index=False)

# ---------------- Save metrics bundle ----------------
metrics = {
    "settings": {
        "lambda_align": LAMBDA_ALIGN,
        "completion_alpha_cos": ALPHA_COS,
        "completion_beta_adamic_adar": BETA_AA,
        "completion_gamma_faceted_jaccard": GAMMA_FJ,
        "K_values": K_VALUES,
        "no_per_query_true_tail_append": True,
        "hits_mrr_computed_over_covered_queries_only": True,
    },
    "counts": {
        "theorykg_clean_triples": int(len(dfa)),
        "practicekg_clean_triples": int(len(dfh)),
        "entity_align_practice_to_theory": int(len(ent_H_to_A)),
        "entity_align_theory_to_practice": int(len(ent_A_to_H)),
        "relation_align_practice_to_theory": int(len(rel_H_to_A)),
        "relation_align_theory_to_practice": int(len(rel_A_to_H)),
        "markkg_stage0_triples": int(len(merged0)),
        "added_stage1_triples": int(len(added_stage1)),
        "markkg_stage1_triples": int(len(merged1)),
        "added_stage2_triples": int(len(added_stage2)),
        "markkg_stage2_triples": int(len(merged2)),
        "practice_to_theory_eval_rows": int(len(eval_PT)),
        "theory_to_practice_eval_rows": int(len(eval_TP)),
    },
    "bidirectional_summary": bidirectional_summary.to_dict(orient="records"),
    "strict_topk_retrieval_only_coverage": retrieval_diag.to_dict(orient="records"),
}

with open(OUT["metrics_json"], "w") as f:
    json.dump(metrics, f, indent=2)

print("\nAMEF pipeline complete.")
print("Saved outputs:")
for name, path in OUT.items():
    print(f"  {name}: {path}")


# 235908
import networkx as nx
import json
import requests
import time
import pickle  # For saving the citation graph

# Load the saved papers dataset
json_filename = "top_marketing_journals_papers.json"

try:
    with open(json_filename, "r", encoding="utf-8") as f:
        papers = json.load(f)
except FileNotFoundError:
    print(f"❌ File {json_filename} not found. Please ensure it exists.")
    papers = []

# Create a directed citation graph
G = nx.DiGraph()

# Function to fetch forward citations (papers citing the target)
def get_forward_citations(doi):
    url = f"https://opencitations.net/index/coci/api/v1/references/{doi}"
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            return [entry.get("citing", "Unknown") for entry in data if "citing" in entry]
    except requests.exceptions.RequestException as e:
        print(f"❌ Error fetching forward citations for {doi}: {e}")
    return []

# Function to fetch backward citations (papers the target cites)
def get_backward_citations(doi):
    url = f"https://api.crossref.org/works/{doi}"
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            references = data.get("message", {}).get("reference", [])
            return [ref.get("DOI", "Unknown") for ref in references if "DOI" in ref]
    except requests.exceptions.RequestException as e:
        print(f"❌ Error fetching backward citations for {doi}: {e}")
    return []

# Build the citation graph
for paper in papers:
    doi = paper["DOI"]
    G.add_node(doi, title=paper["Title"], citations=paper["Citations"], abstract=paper["Abstract"])

    # Fetch forward and backward citations
    forward_citations = get_forward_citations(doi)
    backward_citations = get_backward_citations(doi)

    # Add edges to the graph
    for citing_doi in forward_citations:
        if citing_doi != "Unknown":
            G.add_edge(citing_doi, doi)  # Citing paper → Target paper

    for cited_doi in backward_citations:
        if cited_doi != "Unknown":
            G.add_edge(doi, cited_doi)  # Target paper → Cited paper

# Save the citation graph for future processing
graph_filename = "citation_graph.pkl"
with open(graph_filename, "wb") as f:
    pickle.dump(G, f)

# Calculate centrality measures
in_degree_centrality = dict(G.in_degree())
pagerank_scores = nx.pagerank(G)
betweenness_centrality = nx.betweenness_centrality(G)

# Identify influential papers
top_influential_papers = {
    "Top_Cited": sorted(in_degree_centrality.items(), key=lambda x: x[1], reverse=True)[:10],
    "Top_PageRank": sorted(pagerank_scores.items(), key=lambda x: x[1], reverse=True)[:10],
    "Top_Betweenness": sorted(betweenness_centrality.items(), key=lambda x: x[1], reverse=True)[:10],
}

# Extract abstracts from influential papers
influential_papers_data = []
for category, papers_list in top_influential_papers.items():
    for doi, score in papers_list:
        if doi in G.nodes:
            influential_papers_data.append({
                "DOI": doi,
                "Title": G.nodes[doi].get("title", "N/A"),
                "Abstract": G.nodes[doi].get("abstract", "N/A"),
                "Score": score,
                "Category": category
            })

# Save all results to JSON
results = {
    "citation_graph": {
        "nodes": list(G.nodes),
        "edges": list(G.edges)
    },
    "top_influential_papers": influential_papers_data
}

output_filename = "citation_network_results.json"

with open(output_filename, "w", encoding="utf-8") as json_file:
    json.dump(results, json_file, indent=4)

print(f"✅ Citation graph saved to {graph_filename}.")
print(f"✅ Citation network analysis saved to {output_filename}.")

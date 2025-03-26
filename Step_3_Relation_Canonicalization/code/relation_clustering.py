import os
import pandas as pd
import numpy as np
import umap
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import silhouette_score
from sentence_transformers import SentenceTransformer
import json
from kneed import KneeLocator  # For better elbow detection
# Create output folder
output_folder = "relation_cluster_ops"
os.makedirs(output_folder, exist_ok=True)

# Load DataFrame
df = pd.read_csv('/home/asaha8/Adobe_phase_2/March_25/Triples_from_papers/generated_definitions_papers.csv')

# Step 1: Extract Unique Relations and Definitions
relation_def_dict = df[['relation', 'relation_definition']].dropna().drop_duplicates().set_index('relation').to_dict()['relation_definition']
relations = list(relation_def_dict.keys())  # Unique relations
relation_defs = list(relation_def_dict.values())  # Corresponding definitions

# Step 2: Encode Relation Definitions using SBERT
model = SentenceTransformer('all-MiniLM-L6-v2')  # Efficient SBERT model
relation_def_embeddings = model.encode(relation_defs, convert_to_numpy=True)

print("Start Clustering Process...")


# Step 3: Apply UMAP for Dimensionality Reduction
umap_reducer = umap.UMAP(n_components=10, metric="cosine", random_state=42)  
reduced_embeddings = umap_reducer.fit_transform(relation_def_embeddings)

# Step 4: Compute Linkage Matrix for Hierarchical Clustering
linkage_matrix = linkage(reduced_embeddings, method='ward')

# Extract distances from the linkage matrix
distances = linkage_matrix[:, 2]

# Step 5: Elbow Method to Find Optimal Distance Threshold
knee_locator = KneeLocator(range(len(distances)), distances, curve="convex", direction="increasing")
optimal_threshold_elbow = distances[knee_locator.knee] if knee_locator.knee is not None else np.median(distances)

print(f"Optimal Distance Threshold from Elbow Method: {optimal_threshold_elbow}")

# Find min and max distances to set a better threshold range
min_distance = np.min(linkage_matrix[:, 2])
max_distance = np.max(linkage_matrix[:, 2])
print(f"Min Distance: {min_distance}, Max Distance: {max_distance}")

# Define distance thresholds dynamically based on actual data
distance_thresholds = np.arange(int(min_distance), int(max_distance), 10)

# Step 6: Test Different Distance Thresholds and Compute Silhouette Scores
silhouette_scores = []
num_clusters_list = []

for threshold in distance_thresholds:
    # Create clusters based on distance threshold
    cluster_labels = fcluster(linkage_matrix, threshold, criterion='distance')
    num_clusters = len(set(cluster_labels))

    # Ensure at least 2 clusters and no singleton clustering (too many clusters)
    if 2 <= num_clusters <= len(relation_defs) * 0.5:  # Allow max 50% of samples as clusters
        score = silhouette_score(reduced_embeddings, cluster_labels, metric="euclidean")
    else:
        score = -1  # Invalid silhouette score for excessive clusters

    silhouette_scores.append(score)
    num_clusters_list.append(num_clusters)

# Step 7: Find the Best Distance Threshold Based on Silhouette Score
valid_indices = [i for i, s in enumerate(silhouette_scores) if s > 0]  # Remove invalid scores

if valid_indices:
    optimal_index = valid_indices[np.argmax([silhouette_scores[i] for i in valid_indices])]
    optimal_threshold = distance_thresholds[optimal_index]
    optimal_clusters = num_clusters_list[optimal_index]
else:
    optimal_threshold = np.median(distances)  # Use median if no valid silhouette scores
    optimal_clusters = len(set(fcluster(linkage_matrix, optimal_threshold, criterion='distance')))

print(f"Optimal Distance Threshold: {optimal_threshold}")
print(f"Optimal Number of Clusters: {optimal_clusters}")

# Step 8: Apply Final Agglomerative Clustering with Optimal Distance Threshold
final_cluster_labels = fcluster(linkage_matrix, optimal_threshold, criterion='distance')

# Step 9: Save Results (Clusters, Distances, Thresholds, and Silhouette Scores)
results_df = pd.DataFrame({
    "Distance_Threshold": distance_thresholds,
    "Silhouette_Score": silhouette_scores,
    "Num_Clusters": num_clusters_list
})
results_df.to_csv(os.path.join(output_folder, "distance_threshold_silhouette_scores.csv"), index=False)

# Save final clustering results
clustered_df = pd.DataFrame({"Relation": relations, "Definition": relation_defs, "Cluster": final_cluster_labels})
clustered_df.to_csv(os.path.join(output_folder, "optimized_clustered_relation_definitions.csv"), index=False)

# Convert all NumPy float values to native Python float
results_metadata = {
    "optimal_distance_threshold": float(optimal_threshold),
    "optimal_num_clusters": int(optimal_clusters),
    "min_distance": float(min_distance),
    "max_distance": float(max_distance),
    "optimal_distance_threshold_elbow": float(optimal_threshold_elbow),
    "distance_thresholds": [float(th) for th in distance_thresholds],
    "silhouette_scores": [float(score) for score in silhouette_scores],
    "num_clusters_list": [int(nc) for nc in num_clusters_list]
}

# Save the JSON metadata
with open(os.path.join(output_folder, "clustering_metadata.json"), "w") as json_file:
    json.dump(results_metadata, json_file, indent=4)

# Step 10: Save & Plot Elbow Method for Distance Threshold Selection
plt.figure(figsize=(10, 5))
plt.plot(range(len(distances)), distances, marker="o", linestyle="-", color="b")
plt.axvline(knee_locator.knee, color="r", linestyle="--", label=f"Elbow Threshold: {optimal_threshold_elbow:.2f}")
plt.xlabel("Cluster Merges")
plt.ylabel("Distance")
plt.title("Elbow Method for Distance Threshold Selection")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(output_folder, "elbow_method_distance_threshold.png"))  # Save the plot
plt.show()

# Step 11: Save Silhouette Score vs. Distance Threshold Plot
plt.figure(figsize=(10, 5))
plt.plot(distance_thresholds, silhouette_scores, marker="o", linestyle="-", color="b")
plt.axvline(optimal_threshold, color="r", linestyle="--", label=f"Optimal Threshold: {optimal_threshold:.2f}")
plt.xlabel("Distance Threshold")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score vs Distance Threshold")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(output_folder, "silhouette_score_vs_distance_threshold.png"))  # Save the plot
plt.show()

print(f"Final Clustering Saved: {os.path.join(output_folder, 'optimized_clustered_relation_definitions.csv')}")
print(f"Intermediate results saved in {output_folder}:")
print("- distance_threshold_silhouette_scores.csv")
print("- clustering_metadata.json")
print("- elbow_method_distance_threshold.png")
print("- silhouette_score_vs_distance_threshold.png")



from sklearn.metrics.pairwise import cosine_distances
import numpy as np
import pandas as pd

# Load clustered relations
df_clusters = pd.read_csv(os.path.join(output_folder, "optimized_clustered_relation_definitions.csv"))

# Compute embeddings for relation definitions
relation_def_embeddings = model.encode(df_clusters["Definition"].tolist(), convert_to_numpy=True)

# Initialize dictionary to store representative relations
representative_relations = {}

for cluster_id in df_clusters["Cluster"].unique():
    cluster_data = df_clusters[df_clusters["Cluster"] == cluster_id]  # Get all rows for this cluster
    cluster_indices = cluster_data.index  # Get actual row indices
    cluster_embeddings = relation_def_embeddings[cluster_indices]  # Extract embeddings

    if len(cluster_data) == 1:
        # If only one relation in cluster, assign it directly
        representative_relations[cluster_id] = cluster_data.iloc[0]["Relation"]
    else:
        # Compute centroid
        centroid = np.mean(cluster_embeddings, axis=0)

        # Compute distances from centroid
        distances = cosine_distances(cluster_embeddings, centroid.reshape(1, -1)).flatten()

        # Get index of closest relation(s)
        closest_idx = np.argmin(distances)

        representative_relations[cluster_id] = cluster_data.iloc[closest_idx]["Relation"]

# Convert to DataFrame and save
rep_df = pd.DataFrame(list(representative_relations.items()), columns=["Cluster", "Representative_Relation"])
rep_df.to_csv(os.path.join(output_folder, "representative_relations_fixed.csv"), index=False)

print("Fixed Representative relations saved: representative_relations_fixed.csv")

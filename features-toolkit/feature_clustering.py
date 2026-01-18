import numpy as np
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import silhouette_score
import ast
import tokenize
import io

import re
from typing import List, Dict, Any, Tuple, Optional
from collections import Counter

from scipy.spatial.distance import cdist
from scipy.spatial.distance import cosine

import json

class RepoGraphClusterer:
    """
    LSA-based clustering for repository graphs containing classes, functions, and files.
    """
    
    def __init__(self, repo_graph, n_clusters: int = 10, lsa_components: int = 50, 
                 max_features: int = 1000, include_graph_features: bool = True):
        self.graph = repo_graph
        self.n_clusters = n_clusters
        self.lsa_components = lsa_components
        self.max_features = max_features
        self.include_graph_features = include_graph_features
        
        self.vectorizer = None
        self.svd = None
        self.kmeans = None
        self.type_encoder = None

        self.clusters = None

    def find_stop_words(self) -> list[str]:
        """
        Extract documents from nodes
        """
        node_list = list(self.graph.nodes())
        all_words = []
        
        for node in node_list:
            node_data = self.graph.nodes[node]
            if node_data:
                for key, value in node_data.items():
                    if key == 'type' and value == "file":
                        content = self.extract_node_content(node)
                        words = self.extract_and_tokenize(content)
                        all_words += words
                        break 

        most_common = Counter(all_words).most_common(20) 
        stop_words = [word.lower() for word, count in most_common]

        return stop_words
        
    def extract_node_content(self, node: Any) -> str:
        """
        Extract textual content from a graph node.
        """
        content_parts = ""
        
        node_data = self.graph.nodes[node]
        if node_data:
            for key, value in node_data.items():
                if key == 'code':
                    content_parts += value
        
        return content_parts

    def extract_and_tokenize(self, code):
        """Extract all identifiers and comments, split into individual words"""
        all_words = []
        
        tree = ast.parse(code)
        
        # Extract function names
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                if node.name != '__init__':
                    words = self.split_identifier(node.name)
                    all_words.extend(words)
            
            elif isinstance(node, ast.ClassDef):
                words = self.split_identifier(node.name)
                all_words.extend(words)
            
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        words = self.split_identifier(target.id)
                        all_words.extend(words)

            elif isinstance(node, ast.FunctionDef) or isinstance(node, ast.ClassDef):
                docstring = ast.get_docstring(node)
                if docstring:
                    docstring_words = docstring.split()
                    all_words.extend([w.lower() for w in docstring_words])
        
        # Extract comments and split by spaces
        try:
            tokens = tokenize.generate_tokens(io.StringIO(code).readline)
            for token in tokens:
                if token.type == tokenize.COMMENT:
                    # Remove the '#' and split by whitespace
                    comment_text = token.string.lstrip('#').strip()
                    comment_words = comment_text.split()
                    all_words.extend([w.lower() for w in comment_words])
        except tokenize.TokenError:
            pass
        
        return all_words
    
    def split_identifier(self, name):
        """Split identifier by underscores and camelCase"""
        # First split by underscores
        parts = name.split('_')
        
        # Then split each part by camelCase
        words = []
        for part in parts:
            camel_split = re.sub('([A-Z])', r' \1', part).split()
            words.extend([w.lower() for w in camel_split if w])
        
        return words
    
    def extract_ast_patterns(self, ast_node) -> List[str]:
        """Extract patterns from AST nodes."""
        patterns = []
        
        if ast_node is None:
            return patterns
        
        try:
            # AST node types
            for node in ast.walk(ast_node):
                patterns.append(f"ast_{type(node).__name__}")

        except:
            pass

        print("allegedly getting a pattern:")
        print(patterns)
        
        return patterns
    
    def create_enhanced_features(self, tfidf_matrix: np.ndarray, 
                                repo_graph: nx.Graph, 
                                node_list: List[Any]) -> np.ndarray:
        """
        Combine TF-IDF features with graph structure and node types.
        """
        features = [tfidf_matrix]
        
        if self.include_graph_features:
            # Add adjacency matrix features
            try:
                adj_matrix = nx.adjacency_matrix(repo_graph, nodelist=node_list)
                features.append(adj_matrix.toarray())
            except:
                print("Warning: Could not create adjacency matrix")
        
        return tfidf_matrix
    
    def fit_transform(self, repo_graph: nx.Graph, stop_ws: list[str]) -> np.ndarray:
        """
        Fit the clustering model and return cluster assignments.
        
        Args:
            repo_graph: NetworkX graph representing the repository structure
            
        Returns:
            Array of cluster assignments for each node
        """
        # Extract documents from nodes
        node_list = list(repo_graph.nodes())
        documents = []
        
        for node in node_list:
            node_data = self.graph.nodes[node]
            if node_data:
                for key, value in node_data.items():
                    if key == 'type' and not (value == "directory"):
                        content = self.extract_node_content(node)
                        documents.append(" ".join(self.extract_and_tokenize(content)))
                        break       

        print(len(documents))
        
        if not documents:
            raise ValueError("No documents found in the repository graph")
        
        # Vectorize documents
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            stop_words=stop_ws,
            max_df=0.95
        )
        
        try:
            X_tfidf = self.vectorizer.fit_transform(documents)
        except ValueError as e:
            print(f"TF-IDF vectorization failed: {e}")
            # Fallback to simple word counting
            X_tfidf = self.vectorizer.fit_transform([' '.join(doc.split()) for doc in documents])
        
        # Apply LSA
        n_components = min(self.lsa_components, len(documents), X_tfidf.shape[1])
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        X_lsa = self.svd.fit_transform(X_tfidf)
        
        # Create enhanced features
        X_enhanced = self.create_enhanced_features(X_lsa, repo_graph, node_list)
        
        # Cluster
        self.kmeans = KMeans(n_clusters=min(self.n_clusters, len(documents)), 
                           random_state=42, n_init=10)
        clusters = self.kmeans.fit_predict(X_enhanced)
        
        return clusters
    
    def get_cluster_summary(self, repo_graph: nx.Graph, clusters: np.ndarray) -> Dict[int, Dict]:
        """
        Generate a summary of each cluster.
        
        Args:
            repo_graph: The repository graph
            clusters: Cluster assignments
            
        Returns:
            Dictionary with cluster summaries
        """
        all_nodes = list(repo_graph.nodes())
        node_list = []
        
        for node in all_nodes:
            node_data = self.graph.nodes[node]
            if node_data:
                for key, value in node_data.items():
                    if key == 'type' and not (value == "directory"):
                        node_list.append(node)
                        break

        cluster_summary = {}
        
        for cluster_id in range(self.n_clusters):
            cluster_nodes = [node_list[i] for i in range(len(node_list)) if clusters[i] == cluster_id]
            
            # Node type distribution
            type_counts = {}
            for node in cluster_nodes:
                node_data = repo_graph.nodes[node]
                if node_data:
                    for key, value in node_data.items():
                        if key == "type":
                            node_type = value
                            type_counts[node_type] = type_counts.get(node_type, 0) + 1
            
            # Common terms
            cluster_docs = [" ".join(self.extract_and_tokenize(self.extract_node_content(node))) for node in cluster_nodes]
            
            cluster_tfidf = self.vectorizer.transform(cluster_docs)
            feature_names = self.vectorizer.get_feature_names_out()
            mean_scores = np.mean(cluster_tfidf.toarray(), axis=0)
            top_indices = np.argsort(mean_scores)[-10:][::-1]
            top_terms = [feature_names[i] for i in top_indices if mean_scores[i] > 0]
            
            cluster_summary[cluster_id] = {
                'size': len(cluster_nodes),
                'node_types': type_counts,
                'top_terms': top_terms,
                'nodes': [getattr(node, 'name', str(node)) for node in cluster_nodes[:]]  # First 10 nodes
            }

        json_data = json.dumps(cluster_summary, indent=2)
    
        with open("repo_clusters.json", 'w') as f:
            f.write(json_data)
        print(f"JSON saved to {"repo_clusters.json"}")
        
        return cluster_summary
    
    def add_cluster_edges(self, repo_graph: nx.Graph, clusters: np.ndarray) -> nx.Graph:
        """
        Add feature edges between nodes in the same cluster.
        """
        # Get the list of nodes that were clustered (excluding directories)
        all_nodes = list(repo_graph.nodes())
        clustered_nodes = []
        
        for node in all_nodes:
            node_data = repo_graph.nodes[node]
            if node_data:
                for key, value in node_data.items():
                    if key == 'type' and not (value == "directory"):
                        clustered_nodes.append(node)
                        break
        
        # Group nodes by cluster
        cluster_groups = {}
        for i, cluster_id in enumerate(clusters):
            if cluster_id not in cluster_groups:
                cluster_groups[cluster_id] = []
            cluster_groups[cluster_id].append(clustered_nodes[i])
        
        # Add edges between nodes in the same cluster
        edges_added = 0
        for cluster_id, nodes in cluster_groups.items():
            # Connect each node to every other node in the cluster
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    # add cluster info to existing edge
                    repo_graph.add_edge(nodes[i], nodes[j], type='feature', cluster=cluster_id)
                    edges_added += 1
        
        print(f"Added {edges_added} feature edges across {len(cluster_groups)} clusters")
        return repo_graph
    
    def add_cluster_edges_knn(self, repo_graph: nx.Graph, clusters: np.ndarray, k: int = 5) -> nx.Graph:
        """
        Add feature edges between each node and its k nearest neighbors in the same cluster.
        """
        all_nodes = list(repo_graph.nodes())
        clustered_nodes = []
        
        for node in all_nodes:
            node_data = repo_graph.nodes[node]
            if node_data:
                for key, value in node_data.items():
                    if key == 'type' and not (value == "directory"):
                        clustered_nodes.append(node)
                        break
        
        # Group nodes by cluster
        cluster_groups = {}
        for i, cluster_id in enumerate(clusters):
            if cluster_id not in cluster_groups:
                cluster_groups[cluster_id] = []
            cluster_groups[cluster_id].append((clustered_nodes[i], i))
        
        # Get LSA embeddings for distance calculation
        X_lsa = self.svd.transform(self.vectorizer.transform(
            [" ".join(self.extract_and_tokenize(self.extract_node_content(node))) 
            for node in clustered_nodes]
        ))
        
        edges_added = 0
        for cluster_id, node_indices in cluster_groups.items():
            nodes = [n for n, _ in node_indices]
            indices = [i for _, i in node_indices]
            
            if len(nodes) <= k:
                # If cluster smaller than k, connect all pairs
                for i in range(len(nodes)):
                    for j in range(i + 1, len(nodes)):
                        repo_graph.add_edge(nodes[i], nodes[j], type='feature', cluster=cluster_id)
                        edges_added += 1
            else:
                # Connect each node to k nearest neighbors
                cluster_embeddings = X_lsa[indices]
                distances = cdist(cluster_embeddings, cluster_embeddings, metric='cosine')
                
                for i, node in enumerate(nodes):
                    # Get k nearest neighbors (excluding self)
                    nearest = np.argsort(distances[i])[1:k+1]
                    for j in nearest:
                        repo_graph.add_edge(node, nodes[j], type='feature', cluster=cluster_id)
                        edges_added += 1
        
        print(f"Added {edges_added} feature edges (k={k}) across {len(cluster_groups)} clusters")
        return repo_graph
    
    def get_k_nearest_in_cluster(self, node: Any,  k: int = 10) -> List[Tuple[Any, float]]:
        """
        Get k nearest nodes that are in the same cluster as the given node.
        """
        
        # Get all clusterable nodes
        all_nodes = list(self.graph.nodes())
        clustered_nodes = []
        
        for n in all_nodes:
            node_data = self.graph.nodes[n]
            if node_data:
                for key, value in node_data.items():
                    if key == 'type' and not (value == "directory"):
                        clustered_nodes.append(n)
                        break
        
        if node not in clustered_nodes:
            raise ValueError(f"Node {node} not found in clustered nodes")
        
        # Find the cluster of the target node
        node_idx = clustered_nodes.index(node)
        target_cluster = self.clusters[node_idx]
        
        # Get nodes in the same cluster
        same_cluster_nodes = [
            (clustered_nodes[i], i) 
            for i in range(len(clustered_nodes)) 
            if self.clusters[i] == target_cluster and i != node_idx
        ]
        
        if not same_cluster_nodes:
            return []
        
        # Get embeddings
        documents = [
            " ".join(self.extract_and_tokenize(self.extract_node_content(n))) 
            for n in clustered_nodes
        ]
        X_tfidf = self.vectorizer.transform(documents)
        X_lsa = self.svd.transform(X_tfidf)
        
        node_embedding = X_lsa[node_idx]
        
        # Calculate distances only to same-cluster nodes
        distances = []
        for other_node, other_idx in same_cluster_nodes:
            distance = cosine(node_embedding, X_lsa[other_idx])
            distances.append((other_node, distance))
        
        # Sort and return top k
        distances.sort(key=lambda x: x[1])
        return distances[:min(k, len(distances))]
def cluster_repo_graph(repo_graph: nx.Graph, 
                      n_clusters: int = 15, 
                      lsa_components: int = 50,
                      max_features: int = 1000,
                      include_graph_features: bool = True, 
                      knn_edges: bool = False) -> Tuple[np.ndarray, RepoGraphClusterer, Dict]:
    """
    Convenience function to cluster a repository graph.
    
    Args:
        repo_graph: NetworkX graph representing the repository
        n_clusters: Number of clusters to create
        lsa_components: Number of LSA components
        max_features: Maximum features for TF-IDF
        include_graph_features: Whether to include graph structure features
        
    Returns:
        Tuple of (cluster_assignments, clusterer_object, cluster_summary)
    """
    clusterer = RepoGraphClusterer(
        repo_graph=repo_graph,
        n_clusters=n_clusters,
        lsa_components=lsa_components,
        max_features=max_features,
        include_graph_features=include_graph_features
    )

    # find most common words (usually python and english words to ignore)
    stop_words = clusterer.find_stop_words()
    print(stop_words)
    
    clusters = clusterer.fit_transform(repo_graph, stop_words)
    summary = clusterer.get_cluster_summary(repo_graph, clusters)

    clusterer.clusters = clusters

    repo_graph = clusterer.add_cluster_edges_knn(repo_graph, clusters)
    #repo_graph = clusterer.add_cluster_edges(repo_graph, clusters)
    
    return clusters, clusterer, summary

"""Prototype based classification.

Based on cosine distance similarity embedding and prototypes.

Authors:
    Wolfgang Funk <wofunk@web.de>

"""

from sentence_transformers import SentenceTransformer

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans

import torch
from torch_geometric_median import geometric_median

import numpy as np
from numpy.typing import NDArray

from tqdm import tqdm


def medoid(X):
    dist = np.linalg.norm(X[:, None] - X[None, :], axis=2)
    return X[np.argmin(dist.sum(axis=1))]


def geom_median(X):
    X_t = torch.tensor(X, dtype=torch.float32, device="cuda")
    result = geometric_median(X_t)  # returns a torch tensor
    return result.median.cpu().numpy()  # convert back to NumPy


def kmeans_prototypes(X, k):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(X)
    return km.cluster_centers_


class SimilarityChecker:
    """Similarity check based on cosine similarity."""
    def __init__(self, model : SentenceTransformer, categories : dict[int, str]):
        """Initialize.
        
        Args:
            model: Sentence Transformer for calulating embeddings
            categories: Dictionary with category label as key and description as value.
        """
        self.model = model
        self.categories = categories

    def build_prototypes(
        self, 
        texts_by_cat : dict[int, list[str]],
        vanilla_mean=True,
        show_progress=True
    ) -> dict[int, list[NDArray[np.float32]]]:
        """Calculate prototype for each category based on embeddings.
        
        Args:
           texts_by_cat: Dictionary with category label as key and list of texts as value.
           vanilla_mean: True: Calculate straightforward mean of all embeddings.
                         Otherwise use geometric mean or centroids of K-Means clusters,
                         depending on number of available texts for each category.
                         Default: True
            show_progress: Default: True.
        
        Returns:
            Dictionary of prototypes. Category label as key and list of prototypes as values.
            There may be one up to four prototypes for each category, depending on method for
            mean calculation. 
        """
        protos = {}
        for cat, examples in tqdm(texts_by_cat.items(), disable=(not show_progress)):
            embeddings_for_cat = self.model.encode(examples, convert_to_numpy=True, show_progress_bar=False)
            if not vanilla_mean:
                n = len(embeddings_for_cat)
                if n == 1:
                    proto = [embeddings_for_cat[0]]
                elif n <= 10:
                    proto = [geom_median(embeddings_for_cat)]
                elif n <= 50:
                    proto = kmeans_prototypes(embeddings_for_cat, k=2)
                else:
                    proto = kmeans_prototypes(embeddings_for_cat, k=4)
                protos[cat] = np.vstack(proto)                    
            else:
                proto = embeddings_for_cat.mean(axis=0)
                protos[cat] = proto.reshape(1, -1)  # make 2D array
            
        return protos
        
    def proto_classify(
            self, 
            text : str, 
            prototypes : dict[int, list[NDArray[np.float32]]], 
            top_k=5
    ) -> list[tuple[int, np.float32]]:
        """Classify based on prototypes.
        
        Args:
            text: Text to be classified.
            prototypes:  Dictionary of prototypes. 
                         Category label as key and list of prototypes as values.
            top_k: Number of top matches to return. Default: 5

        Returns:
            List of top matches. Tuple of category label and similarity value for each match.
        """
        emb = self.model.encode(text, convert_to_numpy=True)
        emb = emb.reshape(1, -1)
        scores = {}
        for label, proto in prototypes.items():
            sims = cosine_similarity(emb, proto)
            scores[label] = sims.max()  # may be multiple values (one for each cluster center)
        scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return scores[:top_k]

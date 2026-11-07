"""Creation of Datasets and related data structures.

To be used with SentenceTransformer lib (https://www.sbert.net)

"""

import numpy as np
from datasets import Dataset


class DatasetSampler():
    """Creates different data sets. 
    
    The data data sets are sampled from pairs of category labels and text samples like:

        (7402, 'aufsteckbare Brause der Gießkanne')
        (7402, 'Messer zum Schneiden von Weiden und Reben')
        (7402, 'dünnes, lattenähnliches Querholz zwischen den Eggenbäumen')

    Examples:
        data = loader.load_data(TRAIN_DATA_PATH)  # Load pairs
        sampler = DatasetSampler(data)

        # Get a dictionary with category label as key and a list with a 
        # maximum of 3 texts for this category as value.
        texts_by_cat = sampler.get_texts_by_category(max_texts_per_cat=3)

        # Create a Dataset with a maximum 50 positive text pairs per category.
        train_dataset = sampler.create_positive_text_pairs_dataset(max_pairs_per_cat=50)

    """
    def __init__(self, data : list[tuple[int, str]]):
        """Initialize.
        
        Args:
            data: list of tuples of category label and text sample.
        
        """
        self._texts_by_cat : dict[int, list[str]] = {}  # Collect samples per ID
        for item in data:
           self._texts_by_cat.setdefault(item[0], []).append(item[1])
        self._rng = np.random.default_rng(seed=42)  # make sampling reproducable

    def get_texts_by_category(self, max_texts_per_cat=0) -> dict[int, list[str]]:
        """Get a list of texts for each category.

        Args:
            max_texts_per_cat: Maximum number of texts to sample per category.
                               If 0 (default) all available texts are used.
                               Otherwise max_texts_per_cat texts are sampled randomly 
                               if number of available texts is greater than max_texts_per_cat
                               for a category.

        Returns:
            Dictionary with category label as key and list of texts as value.
        
        """
        if not max_texts_per_cat:
            return self._texts_by_cat
        texts_by_cat : dict[int, list[str]] = {}
        for cat, texts in self._texts_by_cat.items():
            texts = np.array(texts)
            selected_idx = self._rng.choice(len(texts), size=min(len(texts), max_texts_per_cat), replace=False)
            texts_by_cat[cat] = list(texts[selected_idx])
        return texts_by_cat

    def create_positive_text_pairs_dataset(self, max_pairs_per_cat=100) -> Dataset:
        """Create a dataset with positive text pairs.

        Args:
            max_pairs_per_cat: Maximum number of text pairs per category.
                               If number of combinations of texts for a category is greater
                               then only max_pairs_per_cat pairs are sampled randomly.
                               Defaults to 100.

        Returns:
            Dataset with positive text pairs.
        
        """
        pairs = []
        for _, texts in self._texts_by_cat.items():
            texts = np.array(texts)
            n = len(texts)
            n_combi = (n * (n-1)) // 2
            i, j = np.triu_indices(n, k=1)  # off-diagonal unique index pairs (i[k], j[k])
            all_pairs = np.column_stack((texts[i], texts[j]))
            selected_idx = self._rng.choice(len(all_pairs), size=min(n_combi, max_pairs_per_cat), replace=False)
            selected_pairs = all_pairs[selected_idx]
            pairs.extend(selected_pairs)

        arr = np.array(pairs, dtype=object)
        self._rng.shuffle(arr)
        pairs = arr.tolist()
        dataset = Dataset.from_dict({"texts_1": [p[0] for p in pairs], "texts_2": [p[1] for p in pairs]})
        return dataset

    def create_positive_cat_text_pairs_dataset(
            self,
            catdesc_by_label : dict[int, str],
            max_pairs_per_cat=0,
            min_pairs_per_cat=0
            ) -> Dataset:
        """Create a dataset with positive pairs of category description and text.

        Args:
            catdesc_by_label: Dictionary with category label as key and description as value.
            max_pairs_per_cat: Maximum number of category description / text pairs per category.
                               If 0 (default) all available pairs are used. 
                               Otherwise if number of pairs for a category is greater 
                               max_pairs_per_cat pairs are sampled randomly.
            min_pairs_per_cat: Minimum number of category description / text pairs per category required.
                               If 0 (default) only available pairs are used, else pairs are duplicated
                               in round robin way until required number is reached.

        Returns:
            Dataset with positive category description / text pairs.

        Raises:
            ValueError: A non-existing category identifier was detected.
        
        """
        pairs = []
        for cat, texts in self._texts_by_cat.items():
            if cat not in catdesc_by_label:  # Should never happen for thoroughly prepared data.
                raise ValueError(f"Invalid category {cat}.")
            if min_pairs_per_cat and len(texts) < min_pairs_per_cat:
                i = 0
                ori_len = len(texts)
                while len(texts) < min_pairs_per_cat:
                    texts.append(texts[i % ori_len])
                    i += 1
            if not max_pairs_per_cat or len(texts) <= max_pairs_per_cat:
                # Append all existing pairs
                for text in texts:
                    pairs.append((catdesc_by_label[cat], text))
            else:
                # Sample random texts
                selected_idx = self._rng.choice(len(texts), size=max_pairs_per_cat, replace=False)
                texts = np.array(texts)
                selected_texts = texts[selected_idx]
                for text in selected_texts:
                    pairs.append((catdesc_by_label[cat], text))

        arr = np.array(pairs, dtype=object)
        self._rng.shuffle(arr)
        pairs = arr.tolist()
        anchors = []
        positives = []
        for cat, text in pairs:
            anchors.append(cat)
            positives.append(text)
        dataset = Dataset.from_dict({
            "anchor": anchors,
            "positives": positives
        })
        return dataset


if __name__ == "__main__":
    import data_loader as loader
    import sys
    from __init__ import *

    try:
        TRAIN_DICTIONARY = sys.argv[1]
    except:
        TRAIN_DICTIONARY = "pfwb"
        pass

    TRAIN_DATA_PATH = os.path.join(cwd, "data", "input", TRAIN_DICTIONARY, f"data_{TRAIN_DICTIONARY}_train.txt")
    CATEGORY_DATA_PATH = os.path.join(cwd, "data", "input", "taxonomie", "post", "sachgruppen_bearbeitet.txt")

    data = loader.load_data(TRAIN_DATA_PATH)
    sampler = DatasetSampler(data)

    texts_by_cat = sampler.get_texts_by_category(max_texts_per_cat=3)

    train_dataset = sampler.create_positive_text_pairs_dataset()

    categories = loader.load_categories(CATEGORY_DATA_PATH)
    train_dataset = sampler.create_positive_cat_text_pairs_dataset(categories)

"""Load train / test / val data or categories from file.

Authors:
    Wolfgang Funk <wofunk@web.de>

"""
from typing import Callable


def load_data(data_path: str, filter: Callable[[int], bool] = lambda x: True) -> list[tuple[int, str]]:
    """Loads samples from tab separated text file.
    
    Args:
        data_path: Full path to file.
        filter: Filter function with category as Parameter. Optional. Default: No filtering.

    Returns:
        List of tuples of int category label and text sample.
    """
    data = []
    print(data_path)
    with open(data_path, encoding="utf-8", mode="rt") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            items = line.split("\t")
            cat = int(items[-1])
            if filter(cat):
                text = items[0].strip()
                data.append((cat, text))
    return data


def load_categories(data_path: str) -> dict[int, str]:
    """Load categories from tab separated text file.
    
    Args:
        data_path: Full path to file.
 
    Returns:
        Dictionary with int category label as key and category description as value.
    """
    categories = {}
    with open(data_path, encoding="utf-8", mode="rt") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            items = line.split("\t")
            cat_number = int(items[0])
            cat_text = items[1].strip()
            categories[cat_number] = cat_text
    return categories

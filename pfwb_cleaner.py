"""Read and clean raw PfWb data.

Raw data are distributed over a set of text files.

Unique records are written to tab separated CSV file.
Format: text\tcategory_label

Result may be easily stored in a single table in a Sqlite database (see main below). 

"""

import re
import data_loader as loader


def clean_text(text):
    text = text.replace("z.B.", " ")
    text = text.replace("bes.", "")
    text = text.replace("»", " ")
    text = text.replace("wie schd", " ")
    text = text.replace("Schallw.", "Schallwort")
    text = text.replace("Bez.", "Bezeichnung")
    text = text.replace("u.", "und")
    text = text.replace("od.", "oder")

    # Remove all substrings enclosed in parentheses
    text = re.sub(r"\([^()]*\)", " ", text)  
    # Remove all punctuation chars but comma and period
    text = re.sub(r"[^\w\s.,]", " ", text)

    # Count abbrevations
    pattern = r'\b\w+\.'
    match_cnt = len(re.findall(pattern, text))
    # Remove samples with more than one or with one abbreviation *and* less than 3 words
    if match_cnt > 1 or (match_cnt == 1 and len(text.split()) < 3):
        return ""

    # Replace all periods
    text = text.replace(".", " ")
    # Replace all combinations of 2 uppercase letters that stand alone
    text = re.sub(r"\b[A-Z]{2}\b", " ", text)
    # Replace 
    
    text = re.sub(r" {2,}", " ", text)  # compress spaces
    text = text.strip()
    
    return text


def read_raw_lines(filename : str) -> list[str]:
    with open(filename, encoding="utf-8", mode="rt") as file:
        lines = file.readlines()
    return lines


def make_records(
    raw_lines : list[str], 
    groups : dict[int, str],
    exclude : dict[int, list[str]]
) -> tuple[list[tuple[str, int]], dict[int, str], int]:
    """Creates records from raw input lines.

    Args:
        raw_lines: list of raw lines as taken from input file.
        groups: dict of categories (k: label, v: description)
        exclude: dict with k: label of category, v: text
                 All examples in a category that contain "text" 
                 are excluded (no case sensitivity).

    Returns:
        List of record tuples and dict of invalid lines (k: line number, v: line).
    """
    bad_lines = {}
    records = []
    ex_cnt = 0
    for idx in range(len(raw_lines)):
        line = raw_lines[idx]
        line = line.strip()
        if not line:
            continue
        try:
            line = line.split("\\")[1]
            text, cat = line.split("#")[:2]
            text = clean_text(text)
            if len(text) < 2:
                continue
            cat = int(cat)
            if cat not in groups:
                bad_lines[idx + 1] = raw_lines[idx]
            elif len(text) > 1 and cat in exclude:
                for exclude_text in exclude[cat]:
                    if text.lower() in exclude_text.lower():
                        ex_cnt += 1
                        break
            else:
                records.append((text, cat))
        except (KeyError, IndexError):
            bad_lines[idx + 1] = raw_lines[idx]
    return records, bad_lines, ex_cnt
        
        
if __name__ == "__main__":
    import sqlite3 as db
    import pandas as pd
    import data_loader as loader

    DATA_DIR = "./data/input/pfwb"
    CATEGORIES_PATH = f"./data/input/taxonomie/post/sachgruppen_bearbeitet.txt"
    RESULT_FILE_PATH = f"{DATA_DIR}/pfwb_unique_pairs.txt"
    DB_FILE_PATH = f"{DATA_DIR}/pfwb.db"
    EXCLUDE_PATH = f"./data/input/evaluation/data_pfwb1000_test.txt"
    DO_EXCLUDE = False
    WRITE_DB = True
    WRITE_LOG = True
    DRY_RUN = False

    exclude_by_category : dict[int, list[str]] = {}
    if DO_EXCLUDE:
        exclude_items = loader.load_data(EXCLUDE_PATH)
        for item in exclude_items:
            exclude_by_category.setdefault(item[0], []).append(item[1])    

    categories = loader.load_categories(CATEGORIES_PATH)
    all_records = []
    all_bad_lines = {}
    all_ex_cnt = 0
    for i in range(1, 7):
        filename = f"BAND{i}.txt"
        print(f"Parsing {filename}")
        raw_lines = read_raw_lines(f"{DATA_DIR}/{filename}")
        records, bad_lines, ex_cnt = make_records(raw_lines, categories, exclude_by_category)
        all_ex_cnt += ex_cnt
        all_records.extend(records)
        all_bad_lines[filename] = bad_lines
    print(f"{len(all_records)} valid records created")
    print(f"{all_ex_cnt} records excluded")
    print(f"{sum([len(lines) for lines in all_bad_lines.values()])} bad records detected")
    if not DRY_RUN and WRITE_LOG:
        for input_file_name, bad_lines in all_bad_lines.items():
            with open(f"{DATA_DIR}/{input_file_name.replace(".txt", "")}_Errors.txt", 
                      encoding="utf-8", mode="wt") as file:
                for line_number, line in bad_lines.items():
                    file.write(f"{line_number:>6}\t{line}")

    df = pd.DataFrame(all_records, columns=["Bedeutung", "Sachgruppe"])
    
    # Write to Sqlite database (dupes included)
    if not DRY_RUN and WRITE_DB:
        print("Creating database ...")
        con = db.connect(DB_FILE_PATH)
        df.to_sql("Belege", con)
        con.close()
        print("... database ready")
    
    # Take out duplicates.
    df.sort_values(by=["Sachgruppe", "Bedeutung"], inplace=True)
    df_unique = df.drop_duplicates(subset=["Sachgruppe", "Bedeutung"])
    if not DRY_RUN:
        df_unique.to_csv(RESULT_FILE_PATH, index=False, header=None, sep="\t", na_rep="")
        
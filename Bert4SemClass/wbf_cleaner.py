"""Reads and cleans WBF tab-separated database export.

Records with multiple subject groups can be replicated for each group or
a subject group can be chosen randomly from the assigned groups.

Example: Following line from the database export will result in two records 
only differing in group or a single record with group 6112 or 7030 chosen randomly:

Aas	Schindaas  streitsüchtige Person  ...  6112;7030

"""

import re
import random


def read_subject_groups(filename):
    """Import subject groups for validation."""
    subject_groups = {}
    with open(filename, encoding="utf-8", mode="rt") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            items = line.split(maxsplit=1)
            subject_groups[int(items[0])] = items[1]
    return subject_groups


def read_raw_lines(filename):
    with open(filename, encoding="utf-8", mode="rt") as file:
        lines = file.readlines()
    return lines


def write_log_file(filename, numbered_lines):
    with open(filename, encoding="utf-8", mode="wt") as file:
        for line_number, line in numbered_lines.items():
            file.write(f"{line_number:>7}: {line}\n")


TO_REPLACE = '"#!?,;:[]()'
TRANS_TABLE = str.maketrans({c: "" for c in TO_REPLACE})

def clean_text(text):
    text = text.replace("in Redensart", "")
    text = text.translate(TRANS_TABLE)
    text = re.sub(r"\s+", " ", text)  # compress whitespace to single space
    text = text.strip()
    return text


def make_records(raw_lines, all_groups, break_up_groups=False):    
    header = raw_lines[0].split("\t")
    header = [s.strip() for s in header]  # No whitespace around column names   
    line_number = 1
    records = []
    bad_lines = {}
    invalid_group_lines = {}
    for line_number in range(1, len(raw_lines)):
        line = raw_lines[line_number]
        line = line.strip()
        if not line:
            continue
        record = line.split("\t")
        if len(record) != len(header):
            bad_lines[line_number] = line
            continue  # Ignore 
        try:
            records.extend(extract_records(record, all_groups, break_up_groups))
        except KeyError:
            invalid_group_lines[line_number] = line
    return records, header, bad_lines, invalid_group_lines
    
        
def extract_records(record, subject_groups, break_up_groups):
    # May have multiple groups      
    groups = record[-1].split(";")
    records = []
    for g in groups:
        g = g.replace(";", "").strip()  # play save: remove remaining semicolons
        if not g:
            continue
        r = record[:-1]
        if g.isdecimal():
            group_id = int(g)
            subject_groups[group_id]  # raises KeyError for invalid group
            r.append(group_id)
        else:
            raise KeyError  # some strange entry for group (e.g. string type)
        records.append(r)
    if len(records) > 1 and not break_up_groups:
        # Randomly select a group
        random_record = random.choice(records)
        records = [random_record]        
    return records


if __name__ == "__main__":
    import pandas as pd
    import sqlite3 as db


    DATA_DIR = "./data/input/wbf"
    CATEGORIES_PATH = f"./data/input/taxonomie/post/sachgruppen_bearbeitet.txt"
    DATA_PATH = f"{DATA_DIR}/wbf_2026-10-08.tab"
    RESULT_FILE_PATH = f"{DATA_DIR}/wbf_unique_pairs.txt"
    DB_FILE_PATH = f"{DATA_DIR}/wbf.db"
    INVALID_RECORDS_FILE_PATH = f"{DATA_DIR}/bad_lines.txt"
    INVALID_GROUPS_FILE_PATH = f"{DATA_DIR}/invalid_groups.txt"
    WRITE_DB = True
    WRITE_LOG = True
    BREAK_UP_GROUPS = False


    groups = read_subject_groups(CATEGORIES_PATH)
    print("Reading raw data ...")
    raw_lines = read_raw_lines(DATA_PATH)
    print("Creating records ...")
    records, header, bad_lines, invalid_group_lines = make_records(raw_lines, groups, break_up_groups=BREAK_UP_GROUPS)
    if WRITE_LOG:
        write_log_file(INVALID_RECORDS_FILE_PATH, bad_lines)
        write_log_file(INVALID_GROUPS_FILE_PATH, invalid_group_lines)

    print("... ready")

    print("Cleaning records ...")
    df = pd.DataFrame(records, columns=header)
    df["Bedeutung"] = df["Bedeutung"].apply(clean_text)
    # "Bedeutung" may be empty string after cleaning => remove record
    df = df[df["Bedeutung"].notna() & (df["Bedeutung"].str.strip() != "")]
    df.sort_values(by=["Sachgruppen", "Bedeutung"], inplace=True)
    print("... ready")

    # Write to Sqlite database (dupes included)
    if WRITE_DB:
        # Uncomment for writing to Sqlite database (dupes included)
        print("Creating database ...")
        con = db.connect(DB_FILE_PATH)
        df.to_sql("Belege", con)
        con.close()
        print("... database ready")    
    
    print("Writing unique records ...")
    df_unique = df.drop_duplicates(subset=["Sachgruppen", "Bedeutung"])
    df_unique = df_unique[df_unique["Bedeutung"].notna() & (df_unique["Bedeutung"].str.strip() != "")]    
    df_unique.loc[df_unique["Sachgruppen"] > 0].to_csv(
        RESULT_FILE_PATH,
        columns=["Bedeutung", "Sachgruppen"],
        index=False,
        header=None,
        sep="\t",
        na_rep="")
    print("... ready")
    

    
    


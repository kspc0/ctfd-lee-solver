"""
helper functions to read and write data
"""

import csv
import os
import hashlib

def read_data(path):
    """Load csv as a dict {column_name: list of floats}."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        names = next(reader) # skip first line (contains variable names)
        cols = list(zip(*[r for r in reader if r]))  # transpose rows to columns
    return {n: [float(v) for v in c] for n, c in zip(names, cols)}

def save_data(path, *columns, header=None, mode="w"):
    """Write columns (flat sequences) as csv.
    Append (mode "a") or write (mode "w") data to csv files."""
    with open(path, mode, newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if header is not None and mode == "w":
            writer.writerow(header)
        writer.writerows(zip(*columns))

def params_hash(params):
    """Avoid overwriting datafiles by identification through a hash string.
    Creates a short, deterministic hash that encodes all parameters."""
    return hashlib.md5(repr(params).encode()).hexdigest()[:8]

def unique_path(path):
    """Avoid overwriting datafiles by adding tailing integers.
        Returns: new unique path extension"""
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    i = 1
    while os.path.exists(f"{base}_{i}{ext}"):
        i += 1
    return f"{base}_{i}{ext}"

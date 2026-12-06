"""Explicit feature group definitions for the phishing dataset.

This module builds explicit lists of feature column names from the
raw CSV header and validates the expected group sizes.
"""
from typing import List
import pandas as pd

import config


def _load_columns() -> List[str]:
    if not config.DATA_RAW_PATH.exists():
        raise FileNotFoundError(
            f"Required dataset not found: {config.DATA_RAW_PATH}\n"
            "Download Version 3 of the Web Page Phishing Detection dataset from:\n"
            "https://data.mendeley.com/datasets/c2gw7fy2j4/3\n"
            "Place dataset_B_05_2020.csv in data/raw/ and run the command again."
        )
    df = pd.read_csv(config.DATA_RAW_PATH, nrows=0)
    return list(df.columns)


try:
    _ALL_COLUMNS = _load_columns()
except FileNotFoundError:
    raise

# Expect 'url' as first column and 'status' as last
if _ALL_COLUMNS[0] != "url" or _ALL_COLUMNS[-1] != "status":
    raise ValueError("Unexpected CSV layout: first column must be 'url' and last column must be 'status'.")

# Exclude url and status for feature lists
_FEATURE_COLUMNS = _ALL_COLUMNS[1:-1]

# Identify group boundaries by column names described in the assignment
try:
    url_start = _FEATURE_COLUMNS.index("length_url")
    url_end = _FEATURE_COLUMNS.index("statistical_report")
    content_start = _FEATURE_COLUMNS.index("nb_hyperlinks")
    content_end = _FEATURE_COLUMNS.index("domain_with_copyright")
    external_start = _FEATURE_COLUMNS.index("whois_registered_domain")
    external_end = _FEATURE_COLUMNS.index("page_rank")
except ValueError as exc:
    raise ValueError("Required feature names not found in dataset header") from exc

# Build explicit lists
URL_FEATURE_COLUMNS = _FEATURE_COLUMNS[url_start : url_end + 1]
CONTENT_FEATURE_COLUMNS = _FEATURE_COLUMNS[content_start : content_end + 1]
EXTERNAL_FEATURE_COLUMNS = _FEATURE_COLUMNS[external_start : external_end + 1]

# Combined lists
URL_CONTENT_FEATURE_COLUMNS = URL_FEATURE_COLUMNS + CONTENT_FEATURE_COLUMNS
ALL_FEATURE_COLUMNS = URL_FEATURE_COLUMNS + CONTENT_FEATURE_COLUMNS + EXTERNAL_FEATURE_COLUMNS

# Validation checks
if len(URL_FEATURE_COLUMNS) != 56:
    raise ValueError(f"Expected 56 URL features, found {len(URL_FEATURE_COLUMNS)}")
if len(CONTENT_FEATURE_COLUMNS) != 24:
    raise ValueError(f"Expected 24 content features, found {len(CONTENT_FEATURE_COLUMNS)}")
if len(EXTERNAL_FEATURE_COLUMNS) != 7:
    raise ValueError(f"Expected 7 external features, found {len(EXTERNAL_FEATURE_COLUMNS)}")
if len(ALL_FEATURE_COLUMNS) != 87:
    raise ValueError(f"Expected 87 total features, found {len(ALL_FEATURE_COLUMNS)}")

# Ensure no overlaps or duplicates
if len(set(URL_FEATURE_COLUMNS)) != len(URL_FEATURE_COLUMNS):
    raise ValueError("Duplicate names found in URL feature list")
if set(URL_FEATURE_COLUMNS) & set(CONTENT_FEATURE_COLUMNS):
    raise ValueError("Overlap found between URL and content feature lists")
if set(URL_FEATURE_COLUMNS) & set(EXTERNAL_FEATURE_COLUMNS):
    raise ValueError("Overlap found between URL and external feature lists")
if set(CONTENT_FEATURE_COLUMNS) & set(EXTERNAL_FEATURE_COLUMNS):
    raise ValueError("Overlap found between content and external feature lists")

__all__ = [
    "URL_FEATURE_COLUMNS",
    "CONTENT_FEATURE_COLUMNS",
    "EXTERNAL_FEATURE_COLUMNS",
    "URL_CONTENT_FEATURE_COLUMNS",
    "ALL_FEATURE_COLUMNS",
]

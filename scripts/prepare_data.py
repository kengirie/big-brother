"""Deprecated: use `big-brother prepare-data` (src/big_brother/data_prep.py)."""

if __name__ == "__main__":
    from big_brother.data_prep import build

    build("data/raw")

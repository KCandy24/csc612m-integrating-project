import csv
import math
import random
from pathlib import Path
import numpy as np
import pandas as pd


NUM_DOCS = 100000
VECTOR_DIMS = 50
BITMASK_BITS = 5
MAX_BITMASK = (1 << BITMASK_BITS) - 1
OUTPUT_FILE = Path(__file__).resolve().parent.parent / "data" / "dummy_vectors.csv"


def main() -> None:
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["doc_id", "bitmask"] + [f"dim_{dimension}" for dimension in range(VECTOR_DIMS)]

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fieldnames)

        for doc_id in range(NUM_DOCS):
            bitmask = random.randint(0, MAX_BITMASK)
            vector = [random.uniform(-1.0, 1.0) for _ in range(VECTOR_DIMS)]
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            normalized_vector = [value / norm for value in vector]

            writer.writerow(
                [doc_id, bitmask]
                + [f"{value:.6f}" for value in normalized_vector]
            )

    print(f"Dummy dataset written to {OUTPUT_FILE}")


TOY_DIMS = 384
TOY_TAGS = 143
PASS_RATES = (0.001, 0.01, 0.1, 0.5, 1.0)
BACKGROUND_TAGS = (1, 2) # every doc has  1 or 2 random tags 


def make_toy(num_docs=NUM_DOCS, num_queries=100, dims=TOY_DIMS, num_tags=TOY_TAGS,
             pass_rates=PASS_RATES, background_tags=BACKGROUND_TAGS, seed=0):
    
    rng = np.random.default_rng(seed)
    words = (num_tags + 31) // 32
    sweep = len(pass_rates)

    def unit_vectors(rows):
        v = rng.uniform(-1.0, 1.0, size=(rows, dims)).astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return v

    vectors = unit_vectors(num_docs)
    masks = np.zeros((num_docs, words), dtype=np.uint32)

    # tag i on each doc with probability pass_rates[i]
    for tag, rate in enumerate(pass_rates):
        has_tag = rng.random(num_docs) < rate
        masks[has_tag, tag // 32] |= np.uint32(1 << (tag % 32))

    # background tags
    low, high = background_tags
    count = rng.integers(low, high + 1, num_docs)
    rows = np.arange(num_docs)
    for slot in range(high):
        on = rows[count > slot]
        tags = rng.integers(sweep, num_tags, on.size)
        np.bitwise_or.at(masks, (on, tags // 32), (np.uint32(1) << (tags % 32).astype(np.uint32)))

    return vectors, masks, unit_vectors(num_queries)


def query_mask(tag, num_tags=TOY_TAGS):
    """mask for a query that asks for one tag"""
    mask = np.zeros((num_tags + 31) // 32, dtype=np.uint32)
    mask[tag // 32] = np.uint32(1 << (tag % 32))
    return mask


def save_toy_parquet(path, vectors, masks, num_tags=TOY_TAGS):
    words = masks.shape[1]
    bits = (masks[:, :, None] >> np.arange(32, dtype=np.uint32)) & 1
    multihot = bits.reshape(len(masks), words * 32)[:, :num_tags].astype(np.int64)
    pd.DataFrame({
        "id": np.arange(len(vectors), dtype=np.float64),
        "categories": [" ".join(f"tag{t}" for t in np.flatnonzero(row)) for row in multihot],
        "abstract": [f"toy doc {i}" for i in range(len(vectors))],
        "abstract_embedding": list(vectors.astype(np.float64)),
        "category_multihot": list(multihot),
    }).to_parquet(path)


if __name__ == "__main__":
    main()

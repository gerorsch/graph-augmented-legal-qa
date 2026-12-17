"""Simula o chunking exato do paper LQ-RAG (chunk_size=1024, overlap=50)."""
import os
from pathlib import Path
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from collections import Counter

if __name__ == "__main__":
    data_path = Path(os.getenv("LQRAG_DATA_DIR", "data/lqrag"))
    print(f"Loading 16 PDFs from {data_path}...")
    reader = SimpleDirectoryReader(input_dir=str(data_path))
    documents = reader.load_data(num_workers=1)  # avoid multiprocessing
    print(f"Documents loaded: {len(documents)}")

    # Paper notebook config
    text_splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=50)
    base_nodes = text_splitter.get_nodes_from_documents(documents)
    print(f"\nBase nodes (chunk_size=1024, overlap=50): {len(base_nodes)}")

    # Sub-chunk sizes [256, 512]
    sub_chunk_sizes = [256, 512]
    all_nodes_count = 0
    for base_node in base_nodes:
        for c in sub_chunk_sizes:
            sub_splitter = SentenceSplitter(chunk_size=c)
            sub_nodes = sub_splitter.get_nodes_from_documents([base_node])
            all_nodes_count += len(sub_nodes)
        all_nodes_count += 1  # the base node itself

    print(f"Total nodes (base + sub_256 + sub_512): {all_nodes_count}")

    # Per-doc breakdown
    per_doc = Counter()
    for n in base_nodes:
        fn = n.metadata.get("file_name", "?")
        per_doc[fn] += 1
    print("\n=== Base nodes per doc (chunk_size=1024) ===")
    for d, n in sorted(per_doc.items()):
        print(f"  {d:<28} {n:>5}")
    print(f"\n  TOTAL: {sum(per_doc.values())}")

    # Comparison with paper Table 1 numbers
    print("\n=== Comparison with paper Table 1 ===")
    print(f"  Training dataset (paper):     1803 docs, 1.28M tokens")
    print(f"  Eval dataset 01:              123 docs")
    print(f"  Eval dataset 02:              154 docs")
    print(f"  Eval dataset 03:              910 docs")
    print(f"  Eval dataset 04:              145 docs")
    print(f"  Eval dataset 05:              255 docs")
    print(f"  Eval dataset 06:              345 docs")
    print(f"  Sum of all:                   {1803+123+154+910+145+255+345} = 3735")
    print(f"")
    print(f"  Our base nodes (this run):    {len(base_nodes)}")
    print(f"  Our total nodes incl subs:    {all_nodes_count}")

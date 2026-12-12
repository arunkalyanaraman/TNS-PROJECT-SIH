"""Evaluate retrieval (Hit@k, MRR) and answers (semantic similarity, refusal).

Usage:
  python scripts/evaluate.py                 # full eval (needs Ollama)
  python scripts/evaluate.py --retrieval-only
  python scripts/evaluate.py --ablation      # chunk-size comparison, retrieval only
"""
import argparse
import _path  # noqa: F401
import chromadb
import numpy as np
import pandas as pd

from rag import config
from rag.chunker import split_documents
from rag.embedder import embed
from rag.loader import load_documents
from rag.retriever import retrieve
from rag.vector_store import build_index, get_collection

EVAL_DIR = config.ROOT / "eval"
NONE = "NONE"


def retrieval_metrics(df: pd.DataFrame, collection, k: int) -> pd.DataFrame:
    hits, rrs, retrieved = [], [], []
    for _, row in df.iterrows():
        titles = [c["metadata"]["title"] for c in retrieve(row.question, k, collection)]
        expected = set(row.expected_source.split("|"))
        ranks = [i for i, t in enumerate(titles, 1) if t in expected]
        hits.append(float(bool(ranks)))
        rrs.append(1 / ranks[0] if ranks else 0.0)
        retrieved.append(" | ".join(titles))
    out = df.copy()
    out["retrieved"], out["hit"], out["rr"] = retrieved, hits, rrs
    return out


def ablation(df: pd.DataFrame, k: int) -> None:
    in_scope = df[df.expected_source != NONE]
    docs = load_documents()
    rows = []
    for size in (400, 800, 1200):
        chunks = split_documents(docs, size, int(size * 0.15))
        name = f"ablation_{size}"
        col = build_index(chunks, name=name)  # temp collection in the main store
        r = retrieval_metrics(in_scope, col, k)
        rows.append({"chunk_size": size, "n_chunks": len(chunks),
                     f"hit@{k}": r.hit.mean(), "mrr": r.rr.mean()})
        chromadb.PersistentClient(path=str(config.CHROMA_DIR)).delete_collection(name)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=config.TOP_K)
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--ablation", action="store_true")
    args = p.parse_args()

    df = pd.read_csv(EVAL_DIR / "test_set.csv")
    if args.ablation:
        ablation(df, args.k)
        return

    collection = get_collection()
    in_scope = df.expected_source != NONE
    res = retrieval_metrics(df, collection, args.k)
    res.loc[~in_scope, ["hit", "rr"]] = np.nan

    if not args.retrieval_only:
        from rag.llm import is_available
        from rag.pipeline import answer
        from rag.prompt import NO_ANSWER

        ok, msg = is_available()
        if not ok:
            raise SystemExit(msg)
        answers = [answer(q, args.k, collection=collection) for q in df.question]
        res["answer"] = [a["answer"] for a in answers]
        res["latency_s"] = [a["latency"] for a in answers]
        sims = (np.array(embed(res.answer.tolist())) * np.array(embed(df.expected_answer.tolist()))).sum(1)
        res["similarity"] = sims.round(3)
        refused = res.answer.str.contains("don't know", case=False)
        res["correct"] = np.where(in_scope, (sims >= 0.7) & ~refused, refused)
        res["manual_score_0_2"] = ""  # fill in by hand for the report

    res.to_csv(EVAL_DIR / "results.csv", index=False)
    print(f"\n== Retrieval (k={args.k}, {in_scope.sum()} in-scope questions) ==")
    print(f"Hit@{args.k}: {res.hit.mean():.3f}   MRR: {res.rr.mean():.3f}")
    if not args.retrieval_only:
        print("\n== Answers ==")
        print(f"Accuracy (sim>=0.7 or correct refusal): {res.correct.mean():.3f}")
        print(f"Mean similarity (in-scope): {res.similarity[in_scope].mean():.3f}")
        print(f"Mean latency: {res.latency_s.mean():.1f}s")
    print(f"\nPer-question results -> {EVAL_DIR / 'results.csv'}")


if __name__ == "__main__":
    main()

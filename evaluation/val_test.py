from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, cast

import numpy as np
import pandas as pd  # type: ignore[import-not-found]

# Allow running as `python evaluation/val_test.py` from the project root (or elsewhere).
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from academiq_single import (  # type: ignore[import-not-found]
    Config,
    answer,
    compute_rouge,
    detect_language,
    load_embedding_model,
    search_across_indexes,
)


def _read_json(path: Path) -> List[Dict[str, Any]]:
    """Read JSON from disk, tolerating UTF-8 BOM."""
    if not path.exists():
        raise FileNotFoundError(str(path))
    try:
        return cast(List[Dict[str, Any]], json.loads(path.read_text(encoding="utf-8")))
    except json.JSONDecodeError:
        return cast(List[Dict[str, Any]], json.loads(path.read_text(encoding="utf-8-sig")))


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
    return float(np.dot(a, b) / denom)


def _now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@dataclass
class ValSummary:
    questions: int
    rouge1: float
    rouge2: float
    rougeL: float
    mean_answer_ref_cosine: float
    mean_answer_context_cosine: float
    hit_at_k: float
    model_name: str
    retrieval_mode: str
    top_k: int
    backend: str


def run_val_test(
    *,
    gt_path: Path,
    model_name: str,
    retrieval_mode: str,
    top_k: int,
    backend: str,
    lang: str,
    limit: Optional[int],
    out_dir: Path,
) -> tuple[pd.DataFrame, ValSummary, Dict[str, Any]]:
    questions = _read_json(gt_path)
    if limit is not None:
        questions = questions[: max(0, int(limit))]

    cfg = Config()
    cfg.ensure_dirs()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    predictions: List[str] = []
    references: List[str] = []
    contexts: List[str] = []
    hit_scores: List[float] = []

    # Reuse the embedding model for similarity computations.
    embedder = load_embedding_model(model_name)

    for q in questions:
        question = str(q.get("question", "")).strip()
        if not question:
            continue

        q_lang = str(q.get("language") or "").strip()
        if q_lang not in {"en", "tr"}:
            q_lang = detect_language(question)

        # Keep language mixing off for lexical/hybrid unless explicitly requested elsewhere.
        index_lang: str | None = q_lang if retrieval_mode in {"lexical", "hybrid"} and q_lang in {"en", "tr"} else None
        search_all_languages = not (index_lang in {"en", "tr"})

        pred = ""
        srcs: List[Dict[str, Any]] = []
        err: str | None = None
        if backend == "none":
            try:
                srcs = cast(
                    List[Dict[str, Any]],
                    search_across_indexes(
                        question,
                        embedder,
                        model_name,
                        top_k=top_k,
                        lang=index_lang,
                        search_all_languages=search_all_languages,
                        retrieval_mode=retrieval_mode,
                    ),
                )
            except Exception as exc:
                err = str(exc)
                srcs = []
        else:
            try:
                out = answer(
                    question,
                    model_name=model_name,
                    backend=cast(Any, backend),
                    rerank=False,
                    top_k=top_k,
                    lang=lang,
                    index_lang=index_lang,
                    search_all_languages=search_all_languages,
                    retrieval_mode=retrieval_mode,
                )
                pred = str(out.get("answer", "")).strip()
                srcs = cast(List[Dict[str, Any]], out.get("sources", []) or [])
            except Exception as exc:
                err = str(exc)
                pred = ""
                srcs = []
        context = "\n\n".join(str(s.get("text", "")).strip() for s in srcs if str(s.get("text", "")).strip())
        ref = str(q.get("reference_answer", "")).strip()

        retrieved_ids = [str(s.get("chunk_id", "")).strip() for s in srcs if str(s.get("chunk_id", "")).strip()]
        relevant_ids = [
            str(x).strip()
            for x in cast(List[Any], q.get("relevant_chunk_ids") or [])
            if isinstance(x, (str, int)) and str(x).strip()
        ]
        hit_at_k = 1.0 if any(r in retrieved_ids[:top_k] for r in relevant_ids) else 0.0

        rows.append(
            {
                "question": question,
                "question_language": q_lang,
                "retrieval_mode": retrieval_mode,
                "top_k": top_k,
                "answer": pred,
                "reference_answer": ref,
                "answer_len": len(pred),
                "reference_len": len(ref),
                "hit@k": hit_at_k,
                "error": err,
                "retrieved_chunk_ids": retrieved_ids,
                "relevant_chunk_ids": relevant_ids,
                "contexts": context,
            }
        )

        predictions.append(pred)
        references.append(ref)
        contexts.append(context)
        hit_scores.append(hit_at_k)

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No valid questions found in ground truth file.")

    rouge = compute_rouge(predictions, references)

    # Embedding-based similarity (answer vs reference) and grounding proxy (answer vs retrieved context).
    answer_emb = np.asarray(embedder.encode(predictions, normalize_embeddings=True, convert_to_numpy=True), dtype="float32")
    ref_emb = np.asarray(embedder.encode(references, normalize_embeddings=True, convert_to_numpy=True), dtype="float32")
    ctx_emb = np.asarray(embedder.encode(contexts, normalize_embeddings=True, convert_to_numpy=True), dtype="float32")

    ans_ref_sims = [_cosine_sim(a, b) for a, b in zip(answer_emb, ref_emb)]
    ans_ctx_sims = [_cosine_sim(a, b) for a, b in zip(answer_emb, ctx_emb)]
    df["answer_ref_cosine"] = ans_ref_sims
    df["answer_context_cosine"] = ans_ctx_sims

    summary = ValSummary(
        questions=int(len(df)),
        rouge1=float(rouge.get("rouge1", 0.0)),
        rouge2=float(rouge.get("rouge2", 0.0)),
        rougeL=float(rouge.get("rougeL", 0.0)),
        mean_answer_ref_cosine=float(np.mean(ans_ref_sims)),
        mean_answer_context_cosine=float(np.mean(ans_ctx_sims)),
        hit_at_k=float(np.mean(hit_scores)),
        model_name=model_name,
        retrieval_mode=retrieval_mode,
        top_k=int(top_k),
        backend=str(backend),
    )

    ragas_report: Dict[str, Any] = {}
    try:  # pragma: no cover - optional dependency behavior
        from datasets import Dataset  # type: ignore[import-not-found]
        from ragas import evaluate  # type: ignore[import-not-found]
        from ragas.metrics import answer_relevancy, faithfulness  # type: ignore[import-not-found]

        ds = Dataset.from_dict(
            {
                "question": df["question"].tolist(),
                "answer": df["answer"].tolist(),
                "contexts": [[c] if isinstance(c, str) and c.strip() else [""] for c in df["contexts"].tolist()],
                "ground_truth": df["reference_answer"].tolist(),
            }
        )
        ragas_res = evaluate(ds, metrics=[answer_relevancy, faithfulness])
        ragas_report = dict(ragas_res)
    except Exception as exc:
        ragas_report = {"enabled": False, "error": str(exc)}

    return df, summary, ragas_report


def main() -> int:
    cfg = Config()
    cfg.ensure_dirs()
    default_gt = cfg.evaluation_dir / "ground_truth.json"

    p = argparse.ArgumentParser(description="End-to-end validation for AcademIQ (RAG generation + metrics).")
    p.add_argument("--gt", default=str(default_gt), help="Ground truth JSON path (default: evaluation/ground_truth.json)")
    p.add_argument("--model", default="paraphrase-multilingual-MiniLM-L12-v2", help="Embedding/index model name")
    p.add_argument("--retrieval", default="hybrid", choices=["dense", "hybrid", "lexical"], help="Retrieval mode")
    p.add_argument("--top-k", type=int, default=5, help="Top-K retrieved chunks")
    p.add_argument("--backend", default="ollama", choices=["ollama", "groq", "none"], help="LLM backend for answer()")
    p.add_argument("--lang", default="tr", choices=["tr", "en"], help="Answer language")
    p.add_argument("--limit", type=int, default=None, help="Limit number of questions")
    p.add_argument("--out-dir", default=str(cfg.results_dir), help="Output directory (default: evaluation/results)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    stamp = _now_stamp()

    df, summary, ragas_report = run_val_test(
        gt_path=Path(args.gt),
        model_name=str(args.model),
        retrieval_mode=str(args.retrieval),
        top_k=int(args.top_k),
        backend=str(args.backend),
        lang=str(args.lang),
        limit=args.limit,
        out_dir=out_dir,
    )

    detail_path = out_dir / f"val_test_detail_{stamp}.csv"
    summary_path = out_dir / f"val_test_summary_{stamp}.json"
    ragas_path = out_dir / f"val_test_ragas_{stamp}.json"

    df.to_csv(detail_path, index=False, encoding="utf-8")
    summary_path.write_text(json.dumps(summary.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")
    ragas_path.write_text(json.dumps(ragas_report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote: {detail_path}")
    print(f"Wrote: {summary_path}")
    print(f"Wrote: {ragas_path}")
    print(json.dumps(summary.__dict__, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

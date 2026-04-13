# -*- coding: utf-8 -*-
# pyright: reportGeneralTypeIssues=false
# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportAssignmentType=false
# pyright: reportCallIssue=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false
# pyright: reportInvalidTypeForm=false
# pyright: reportDuplicateImport=false
# pyright: reportMissingTypeArgument=false
# pyright: reportOptionalSubscript=false
# pyright: reportUnusedVariable=false
# pyright: reportUnusedImport=false
# pyright: reportUnnecessaryIsInstance=false
# pyright: reportMissingImports=false
# pyright: reportReturnType=false
# NOTE: Auto-generated runnable single-file build. Do not edit by hand.
# Generated: 2026-04-13 17:52:05
#
# This file is produced from src/*.py for convenience/readability.
# It keeps third-party imports, but strips intra-project imports (src.*).
#
from __future__ import annotations



# ========================================================================================
# BEGIN src/utils.py
# ========================================================================================
"""Shared utilities for the AcademIQ project."""


import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Optional

from dotenv import load_dotenv  # type: ignore[import-not-found]

# Load environment variables from either project root or config/.env.
# We keep this tolerant because files may move during repo cleanup.
_ROOT_DIR = Path(__file__).resolve().parent
ROOT = _ROOT_DIR
for _env_file in [_ROOT_DIR / ".env", _ROOT_DIR / "config" / ".env"]:
    if _env_file.exists():
        load_dotenv(dotenv_path=_env_file)


def _env_path(name: str, default: str) -> Path:
    """Resolve a path from env var, relative to project root by default."""
    raw = os.getenv(name, default)
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = _ROOT_DIR / p
    return p.resolve()


# Chunk and Hit are plain dict aliases. They were originally TypedDict but the
# type checker on Python 3.14 produces false positives for every dict operation
# (.get, __setitem__, dict() constructor, etc.). Using Dict[str, Any] keeps
# runtime behaviour identical and eliminates ~60 spurious errors.
Chunk = Dict[str, Any]
Hit = Dict[str, Any]


LLMBackend = Literal["ollama", "groq"]


@dataclass
class Config:
    """Project-wide configuration loaded from environment variables."""

    # Base dirs (can be overridden in .env)
    data_dir: Path = _env_path("DATA_DIR", "data")
    vectorstore_dir: Path = _env_path("VECTORSTORE_DIR", "vectorstore")
    models_dir: Path = _env_path("MODELS_DIR", "models")
    evaluation_dir: Path = _env_path("EVALUATION_DIR", "evaluation")

    # Derived dirs (set in __post_init__)
    raw_dir: Path = Path()
    raw_en_dir: Path = Path()
    raw_tr_dir: Path = Path()
    chunks_dir: Path = Path()
    chunks_en_dir: Path = Path()
    chunks_tr_dir: Path = Path()
    embeddings_dir: Path = Path()
    checkpoints_dir: Path = Path()
    fine_tuned_dir: Path = Path()
    results_dir: Path = Path()
    plots_dir: Path = Path()

    # Retrieval + chunking defaults
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5
    rerank_top_k: int = 3

    # Encoder defaults
    vocab_size: int = 32000
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    d_ff: int = 1024
    max_seq_len: int = 512
    dropout: float = 0.1

    def __post_init__(self) -> None:
        self.raw_dir = self.data_dir / "raw"
        # We keep a shared raw/ but support language subfolders for cleaner indexing.
        self.raw_en_dir = self.raw_dir / "en"
        self.raw_tr_dir = self.raw_dir / "tr"
        self.chunks_dir = self.data_dir / "chunks"
        self.chunks_en_dir = self.chunks_dir / "en"
        self.chunks_tr_dir = self.chunks_dir / "tr"
        self.embeddings_dir = self.data_dir / "embeddings"
        self.checkpoints_dir = self.models_dir / "checkpoints"
        self.fine_tuned_dir = self.models_dir / "fine_tuned"
        self.results_dir = self.evaluation_dir / "results"
        self.plots_dir = self.evaluation_dir / "plots"

    def ensure_dirs(self) -> None:
        """Create all required directories if missing."""
        for path in [
            self.data_dir,
            self.vectorstore_dir,
            self.models_dir,
            self.evaluation_dir,
            self.raw_dir,
            self.raw_en_dir,
            self.raw_tr_dir,
            self.chunks_dir,
            self.chunks_en_dir,
            self.chunks_tr_dir,
            self.embeddings_dir,
            self.checkpoints_dir,
            self.fine_tuned_dir,
            self.results_dir,
            self.plots_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        # Some libraries configure the root logger before we do. In that case
        # `basicConfig` becomes a no-op and INFO logs can disappear.
        # Opt-in to forcing our formatting via env var (useful for background jobs).
        force = os.getenv("ACADEMIQ_LOG_FORCE", "0").strip() in {"1", "true", "True", "yes", "YES"}
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            force=force,
        )
    return logger


def get_env(name: str, default: Optional[str] = None) -> Optional[str]:
    return os.getenv(name, default)


def split_text_recursive(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    separators: List[str] | None = None,
) -> List[str]:
    """Dependency-free text splitter (LangChain-like recursive character splitting).

    - Prefers splitting on larger separators first (e.g., paragraph/newline/sentence/space).
    - Produces chunks up to `chunk_size` with `chunk_overlap` characters.
    """
    if chunk_size <= 0:
        return [text]
    overlap = max(0, int(chunk_overlap))
    seps = separators or ["\n\n", "\n", ". ", " ", ""]

    def _split_by_sep(t: str, sep: str) -> List[str]:
        if not t:
            return []
        if sep == "":
            return list(t)
        parts = t.split(sep)
        if len(parts) == 1:
            return [t]
        out: List[str] = []
        for i, p in enumerate(parts):
            if i == 0:
                out.append(p)
            else:
                out.append(sep + p)
        return [x for x in out if x]

    def _recurse(t: str, sep_idx: int) -> List[str]:
        if len(t) <= chunk_size or sep_idx >= len(seps):
            return [t] if t else []
        sep = seps[sep_idx]
        parts = _split_by_sep(t, sep)
        if len(parts) == 1:
            return _recurse(t, sep_idx + 1)
        out: List[str] = []
        buf = ""
        for part in parts:
            if not buf:
                buf = part
                continue
            if len(buf) + len(part) <= chunk_size:
                buf += part
            else:
                if len(buf) > chunk_size and sep_idx + 1 < len(seps):
                    out.extend(_recurse(buf, sep_idx + 1))
                else:
                    out.append(buf)
                buf = part
        if buf:
            if len(buf) > chunk_size and sep_idx + 1 < len(seps):
                out.extend(_recurse(buf, sep_idx + 1))
            else:
                out.append(buf)
        return out

    raw_chunks = [c.strip() for c in _recurse(text, 0) if c and c.strip()]
    if not raw_chunks:
        return []
    if overlap == 0:
        return raw_chunks

    # Add character overlap between adjacent chunks.
    final: List[str] = []
    prev_tail = ""
    for c in raw_chunks:
        if prev_tail:
            c = (prev_tail + c).strip()
        final.append(c)
        prev_tail = c[-overlap:] if overlap < len(c) else c
    return final


if __name__ == "__main__":
    # NOTE: This file is a monolith that previously contained multiple embedded
    # modules, each with its own `if __name__ == "__main__":` block. That caused
    # unintended side effects when running `python academiq_single.py` directly.
    #
    # A single CLI entrypoint is defined at the end of this file.
    pass
# ----------------------------------------------------------------------------------------
# END src/utils.py
# ----------------------------------------------------------------------------------------


# ========================================================================================
# BEGIN src/retriever.py
# ========================================================================================
"""FAISS retriever utilities."""


import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, cast

import faiss  # type: ignore
import numpy as np
from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

# [monolith] stripped: from src.utils import Config, get_logger

log = get_logger(__name__)
_LEXICAL_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)
_TR_LOWER_MAP = str.maketrans({"I": "ı", "İ": "i"})
_TR_STOPWORDS = {
    "acaba",
    "ama",
    "ancak",
    "artık",
    "asla",
    "aslında",
    "az",
    "bana",
    "bazen",
    "bazı",
    "bazıları",
    "belki",
    "ben",
    "beni",
    "benim",
    "beri",
    "bile",
    "bir",
    "biraz",
    "biri",
    "birkaç",
    "birçok",
    "biz",
    "bize",
    "bizi",
    "bizim",
    "bu",
    "buna",
    "bunda",
    "bundan",
    "bunu",
    "bunun",
    "da",
    "daha",
    "de",
    "defa",
    "diye",
    "en",
    "gibi",
    "hala",
    "hangi",
    "hatta",
    "hem",
    "henüz",
    "hep",
    "hepsi",
    "her",
    "hiç",
    "için",
    "ile",
    "ise",
    "kez",
    "ki",
    "kim",
    "kime",
    "kimi",
    "kimin",
    "mı",
    "mi",
    "mu",
    "mü",
    "nasıl",
    "ne",
    "neden",
    "nerde",
    "nerede",
    "nereye",
    "neyi",
    "nin",
    "nın",
    "nun",
    "nün",
    "o",
    "ona",
    "ondan",
    "onlar",
    "onlara",
    "onları",
    "onların",
    "onu",
    "onun",
    "orada",
    "oysa",
    "pek",
    "şey",
    "siz",
    "size",
    "sizi",
    "sizin",
    "sonra",
    "şu",
    "şuna",
    "şunu",
    "şunun",
    "tüm",
    "tümü",
    "ve",
    "veya",
    "ya",
    "yani",
}


def _infer_lang_from_index_key(key: str) -> str | None:
    if key.endswith("_tr"):
        return "tr"
    if key.endswith("_en"):
        return "en"
    return None


@lru_cache(maxsize=1)
def _get_tr_stemmer() -> object | None:
    """Optional Turkish stemmer (NLTK Snowball), if available."""
    try:  # pragma: no cover - optional dependency behavior
        from nltk.stem.snowball import SnowballStemmer  # type: ignore[import-not-found]

        return SnowballStemmer("turkish")
    except Exception:
        return None


def _normalize_for_lexical(text: str, *, lang: str | None) -> str:
    if lang == "tr":
        # Default to the legacy behaviour (casefold) to keep retrieval benchmarks stable.
        # Enable Turkish-specific casing via env var:
        #   ACADEMIQ_TR_BM25_LOWER=turkish
        lower_mode = os.getenv("ACADEMIQ_TR_BM25_LOWER", "legacy").strip().lower()
        if lower_mode in {"turkish", "tr"}:
            # Locale-agnostic lower() mishandles Turkish dotted/dotless I, so we map explicitly.
            text = unicodedata.normalize("NFKC", text)
            return text.translate(_TR_LOWER_MAP).lower()
        return text.casefold()
    return text.casefold()


def _lexical_terms(text: str, *, lang: str | None) -> List[str]:
    normalized = _normalize_for_lexical(text, lang=lang)
    tokens = _LEXICAL_TOKEN_RE.findall(normalized)
    if not tokens:
        return []
    if lang != "tr":
        return tokens

    use_stopwords = os.getenv("ACADEMIQ_TR_BM25_STOPWORDS", "0").strip().lower() in {"1", "true", "yes"}
    use_stemmer = os.getenv("ACADEMIQ_TR_BM25_STEM", "0").strip().lower() in {"1", "true", "yes"}
    stemmer = _get_tr_stemmer() if use_stemmer else None
    out: List[str] = []
    for tok in tokens:
        if use_stopwords and tok in _TR_STOPWORDS:
            continue
        if stemmer is not None:
            try:
                tok = str(getattr(stemmer, "stem")(tok))
            except Exception:
                pass
        out.append(tok)
    return out


def load_chunks(chunks_dir: Path) -> List[Chunk]:
    chunks: List[Chunk] = []
    # chunks_dir can be flat or include lang subfolders (en/tr).
    for chunk_file in Path(chunks_dir).rglob("*_chunks.json"):
        with chunk_file.open("r", encoding="utf-8") as f:
            chunks.extend(cast(List[Chunk], json.load(f)))
    return chunks


def _save_chunks_metadata(chunks: Sequence[Chunk], model_name: str) -> Path:
    config = Config()
    meta_path = config.vectorstore_dir / f"{model_name}_chunks.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(list(chunks), f, ensure_ascii=False, indent=2)
    return meta_path


def _strip_index_lang_suffix(model_name: str) -> str:
    if model_name.endswith("_en") or model_name.endswith("_tr"):
        return model_name[:-3]  # type: ignore
    return model_name


def resolve_embedding_model_name(model_name: str) -> str:
    cfg = Config()
    base_name = _strip_index_lang_suffix(model_name)
    local_paths: Dict[str, str | Path] = {
        "minilm_finetuned": cfg.models_dir / "fine_tuned" / "minilm",
        "berturk_finetuned": cfg.models_dir / "fine_tuned" / "berturk",
        "berturk_baseline": "emrecan/bert-base-turkish-cased-mean-nli-stsb-tr",
    }
    if base_name in local_paths:
        return str(local_paths[base_name])

    local_dir = cfg.models_dir / "fine_tuned" / base_name
    if local_dir.exists():
        return str(local_dir)

    return base_name


@lru_cache(maxsize=8)
def load_embedding_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(resolve_embedding_model_name(model_name))


def build_index(
    chunks: Sequence[Chunk],
    model: SentenceTransformer,
    model_name: str,
    batch_size: int = 32,
) -> Path:
    """Build a FAISS index from chunk texts and persist it under `vectorstore/`.

    What gets written:
    - `data/embeddings/{model_name}_embeddings.npy`: normalized float32 embeddings
    - `vectorstore/{model_name}.index`: FAISS `IndexFlatIP` (inner product)
    - `vectorstore/{model_name}_chunks.json`: chunk metadata used for lookup

    Why `IndexFlatIP` + normalized embeddings:
    - With unit-normalized vectors, inner product == cosine similarity.
    - Flat index is simplest and deterministic; good for prototyping/eval.
    """
    config = Config()
    config.ensure_dirs()

    # Encode each chunk's text into a dense embedding. We normalize so similarity
    # behaves like cosine, and because it tends to stabilize score ranges.
    texts = [str(c.get("text", "")) for c in chunks]
    embeddings = model.encode(  # type: ignore[reportUnknownMemberType]
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype="float32")

    emb_path = config.embeddings_dir / f"{model_name}_embeddings.npy"
    np.save(emb_path, embeddings)
    _save_chunks_metadata(chunks, model_name)

    # FAISS index stores only vectors; we keep the chunk metadata separately.
    index: Any = faiss.IndexFlatIP(int(embeddings.shape[1]))
    index.add(embeddings)

    index_path = config.vectorstore_dir / f"{model_name}.index"
    cast(Any, faiss).write_index(index, str(index_path))
    log.info("FAISS index saved to %s", index_path)
    return index_path


def build_index_from_model_path(
    chunks: Sequence[Chunk],
    model_path: Path,
    model_name: str,
    batch_size: int = 32,
) -> Path:
    model = SentenceTransformer(str(model_path))
    return build_index(chunks, model, model_name, batch_size=batch_size)


def _has_index_files(vectorstore_dir: Path, key: str) -> bool:
    return (vectorstore_dir / f"{key}.index").exists() and (vectorstore_dir / f"{key}_chunks.json").exists()


def list_available_index_keys(model_name: str) -> List[str]:
    config = Config()
    vs = config.vectorstore_dir
    base_name = _strip_index_lang_suffix(model_name)
    keys: List[str] = []

    for candidate in [model_name, base_name, f"{base_name}_en", f"{base_name}_tr"]:
        if candidate not in keys and _has_index_files(vs, candidate):
            keys.append(candidate)
    return keys


def resolve_index_key(model_name: str, lang: str | None = None) -> str:
    """Resolve the index key to load, preferring language-specific indexes when available.

    Naming convention:
      - base: {model_name}.index
      - lang-specific: {model_name}_{lang}.index  where lang in {"en","tr"}

    If model_name is already suffixed (e.g. "..._en"), we keep it as-is.
    """
    config = Config()
    vs = config.vectorstore_dir

    if _has_index_files(vs, model_name):
        return model_name

    if lang in {"en", "tr"} and not model_name.endswith(f"_{lang}"):
        candidate = f"{model_name}_{lang}"
        if _has_index_files(vs, candidate):
            return candidate

    # Last resort: if user passed a suffixed name but files are missing, fall back to base.
    if model_name.endswith("_en") or model_name.endswith("_tr"):
        base = model_name[:-3]  # type: ignore
        if _has_index_files(vs, base):
            return base

    raise FileNotFoundError(f"FAISS index not found for model={model_name} lang={lang} under {vs}")


def resolve_index_keys(
    model_name: str,
    lang: str | None = None,
    *,
    search_all_languages: bool = False,
) -> List[str]:
    if not search_all_languages:
        return [resolve_index_key(model_name, lang=lang)]

    config = Config()
    vs = config.vectorstore_dir
    base_name = _strip_index_lang_suffix(model_name)
    keys: List[str] = []

    if lang in {"en", "tr"}:
        preferred = f"{base_name}_{lang}"
        if _has_index_files(vs, preferred):
            keys.append(preferred)

    for candidate in [base_name, f"{base_name}_en", f"{base_name}_tr", model_name]:
        if candidate not in keys and _has_index_files(vs, candidate):
            keys.append(candidate)

    if not keys:
        raise FileNotFoundError(f"No FAISS indexes found for model={model_name} under {vs}")
    return keys


@lru_cache(maxsize=16)
def _load_index_by_key(key: str) -> Tuple[Any, List[Chunk]]:
    config = Config()
    index_path = config.vectorstore_dir / f"{key}.index"
    meta_path = config.vectorstore_dir / f"{key}_chunks.json"
    index: Any = cast(Any, faiss).read_index(str(index_path))
    with meta_path.open("r", encoding="utf-8") as f:
        chunks = cast(List[Chunk], json.load(f))
    return index, chunks


def load_index(model_name: str, lang: str | None = None) -> Tuple[Any, List[Chunk]]:
    key = resolve_index_key(model_name, lang=lang)
    return _load_index_by_key(key)


def load_indexes(
    model_name: str,
    lang: str | None = None,
    *,
    search_all_languages: bool = False,
) -> List[Tuple[str, Any, List[Chunk]]]:
    keys = resolve_index_keys(model_name, lang=lang, search_all_languages=search_all_languages)
    return [(key, *_load_index_by_key(key)) for key in keys]


def search(
    query: str,
    model: SentenceTransformer,
    index: Any,
    chunks: Sequence[Chunk],
    top_k: int = 5,
) -> List[Hit]:
    query_emb = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)  # type: ignore[reportUnknownMemberType]
    query_emb = np.asarray(query_emb, dtype="float32")
    scores, indices = index.search(query_emb, top_k)
    results: List[Hit] = []
    chunk_list = list(chunks)
    for score, idx in zip(scores[0], indices[0]):  # type: ignore
        if idx < 0 or idx >= len(chunk_list):
            continue
        item: Hit = dict(chunk_list[int(idx)])
        item["score"] = float(score)
        results.append(item)
    return results


@lru_cache(maxsize=16)
def _load_bm25_by_key(key: str) -> Tuple[List[Chunk], Dict[str, float], Dict[str, List[Tuple[int, int]]], List[int], float]:
    _, chunks = _load_index_by_key(key)
    postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    doc_freq: Counter[str] = Counter()
    doc_lengths: List[int] = []
    lang = _infer_lang_from_index_key(key)

    for idx, chunk in enumerate(chunks):
        tokens = _lexical_terms(str(chunk.get("text", "")), lang=lang)
        counts = Counter(tokens)
        doc_lengths.append(sum(counts.values()))
        for term, tf in counts.items():
            doc_freq[term] += 1
            postings[term].append((idx, tf))

    doc_count = max(1, len(chunks))
    avg_doc_len = sum(doc_lengths) / doc_count if doc_lengths else 0.0
    idf = {
        term: math.log(1.0 + (doc_count - freq + 0.5) / (freq + 0.5))
        for term, freq in doc_freq.items()
    }
    return chunks, idf, dict(postings), doc_lengths, avg_doc_len


def search_lexical(
    query: str,
    index_key: str,
    top_k: int = 5,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> List[Hit]:
    """BM25 lexical search over the chunk corpus for a given index_key.

    Used for:
    - `retrieval_mode="lexical"` directly
    - `retrieval_mode="hybrid"` as the lexical half (fused with dense via RRF)
    """
    chunks, idf, postings, doc_lengths, avg_doc_len = _load_bm25_by_key(index_key)
    if not chunks:
        return []

    lang = _infer_lang_from_index_key(index_key)
    query_terms = _lexical_terms(query, lang=lang)
    if not query_terms:
        return []

    # Accumulate BM25 scores per document (chunk).
    scores: Dict[int, float] = defaultdict(float)  # type: ignore
    # Prevent division by zero for tiny corpora.
    normalizer = avg_doc_len if avg_doc_len > 0 else 1.0

    for term in dict.fromkeys(query_terms):
        term_idf = idf.get(term)
        if term_idf is None:
            continue
        for doc_idx, tf in postings.get(term, []):
            doc_len = doc_lengths[doc_idx] if doc_idx < len(doc_lengths) else 0  # type: ignore
            # Standard BM25: idf * (tf*(k1+1)) / (tf + k1*(1 - b + b*dl/avgdl))
            denom = tf + k1 * (1.0 - b + b * (doc_len / normalizer))
            if denom <= 0:
                continue
            scores[doc_idx] += term_idf * (tf * (k1 + 1.0)) / denom  # type: ignore

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]  # type: ignore
    results: List[Hit] = []
    for doc_idx, score in ranked:
        item: Hit = dict(chunks[doc_idx])
        item["bm25_score"] = float(score)
        item["score"] = float(score)
        results.append(item)
    return results


def _hybrid_fuse(
    dense_hits: List[Hit],
    lexical_hits: List[Hit],
    *,
    index_key: str,
    top_k: int,
    rrf_k: int = 60,
) -> List[Hit]:
    """Fuse dense + lexical hits using Reciprocal Rank Fusion (RRF).

    Dense and lexical scores are on different scales, so we fuse by rank:
    `rrf_score += 1/(rrf_k + rank)`.
    """
    fused: Dict[str, Hit] = {}

    for source_name, hits in [("dense", dense_hits), ("lexical", lexical_hits)]:
        for rank, hit in enumerate(hits, start=1):
            chunk_id = str(hit.get("chunk_id", ""))
            if not chunk_id:
                continue

            item = fused.setdefault(chunk_id, dict(hit))
            item["index_key"] = index_key
            # RRF score contribution: 1 / (k + rank). Typical k values are ~50-60.
            item["rrf_score"] = float(item.get("rrf_score", 0.0)) + (1.0 / (rrf_k + rank))

            if source_name == "dense":
                item["dense_score"] = float(hit.get("score", 0.0))
                item["score"] = float(hit.get("score", 0.0))
            else:
                item["bm25_score"] = float(hit.get("bm25_score", hit.get("score", 0.0)))
                if "dense_score" not in item:
                    item["score"] = float(hit.get("bm25_score", hit.get("score", 0.0)))

    merged = sorted(
        fused.values(),
        key=lambda item: (
            float(item.get("rrf_score", 0.0)),
            float(item.get("dense_score", item.get("score", 0.0))),
            float(item.get("bm25_score", 0.0)),
        ),
        reverse=True,
    )
    return merged[:top_k]


def search_across_indexes(
    query: str,
    model: SentenceTransformer,
    model_name: str,
    top_k: int = 5,
    *,
    lang: str | None = None,
    search_all_languages: bool = False,
    retrieval_mode: str = "dense",
) -> List[Hit]:
    """Search across one or more indexes and merge results into a single ranked list.

    - `dense`: FAISS vector search over embeddings
    - `lexical`: BM25 over raw chunk text
    - `hybrid`: dense + lexical fused via rank-based RRF

    If multiple indexes are searched, we keep the best-scoring instance per `chunk_id`.
    """
    if retrieval_mode not in {"dense", "hybrid", "lexical"}:
        raise ValueError(f"Unsupported retrieval_mode={retrieval_mode}")

    best_by_chunk: Dict[str, Hit] = {}
    # For hybrid/lexical, request more candidates per index, otherwise fusion/merge
    # becomes brittle (good results may sit just below top_k in one of the lists).
    per_index_k = max(top_k, 5)
    if retrieval_mode == "hybrid":
        per_index_k = max(top_k * 4, 12)
    elif retrieval_mode == "lexical":
        per_index_k = max(top_k * 3, 10)

    score_field = {
        "dense": "score",
        "hybrid": "rrf_score",
        "lexical": "bm25_score",
    }[retrieval_mode]

    for index_key, index, chunks in load_indexes(
        model_name,
        lang=lang,
        search_all_languages=search_all_languages,
    ):
        if retrieval_mode == "dense":
            hits = search(query, model, index, chunks, top_k=per_index_k)
        elif retrieval_mode == "lexical":
            hits = search_lexical(query, index_key, top_k=per_index_k)
        else:
            dense_hits = search(query, model, index, chunks, top_k=per_index_k)
            lexical_hits = search_lexical(query, index_key, top_k=per_index_k)
            hits = _hybrid_fuse(
                dense_hits,
                lexical_hits,
                index_key=index_key,
                top_k=per_index_k,
            )

        for hit in hits:
            item: Hit = dict(hit)  # type: ignore
            item["index_key"] = index_key
            chunk_id = str(item.get("chunk_id", ""))
            current = best_by_chunk.get(chunk_id)
            # If the same chunk appears across multiple indexes, keep the best one
            # according to the active scoring field for this mode.
            if current is None or float(item.get(score_field, 0.0)) > float(current.get(score_field, 0.0)):
                best_by_chunk[chunk_id] = item

    merged = sorted(
        best_by_chunk.values(),
        key=lambda item: (
            float(item.get(score_field, 0.0)),
            float(item.get("dense_score", item.get("score", 0.0))),
            float(item.get("bm25_score", 0.0)),
        ),
        reverse=True,
    )
    return merged[:top_k]  # type: ignore


if __name__ == "__main__":
    pass
# ----------------------------------------------------------------------------------------
# END src/retriever.py
# ----------------------------------------------------------------------------------------


# ========================================================================================
# BEGIN src/reranker.py
# ========================================================================================
"""Cross-encoder reranker utilities."""


from pathlib import Path
from typing import Dict, Iterable, List

import torch  # type: ignore[import-not-found]
from sentence_transformers import CrossEncoder, InputExample  # type: ignore[import-not-found]
from torch.utils.data import DataLoader  # type: ignore[import-not-found]

# [monolith] stripped: from src.retriever import load_embedding_model, load_indexes, search_across_indexes
# [monolith] stripped: from src.utils import Config, get_logger

log = get_logger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1") -> None:
        cfg = Config()
        local_dir = cfg.models_dir / "fine_tuned" / model_name
        model_ref = str(local_dir) if local_dir.exists() else model_name
        self.model = CrossEncoder(model_ref)

    def rerank(self, query: str, chunks: List[Chunk], top_k: int = 5) -> List[Hit]:
        pairs: List[tuple[str, str]] = [(query, str(c.get("text", ""))) for c in chunks]
        scores = self.model.predict(pairs, convert_to_numpy=True)
        scored: List[Hit] = []
        for c, s in zip(chunks, scores):
            item: Hit = dict(c)
            item["rerank_score"] = float(s)
            scored.append(item)
        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_k]  # type: ignore


def build_reranker_pairs(
    ground_truth_path: Path,
    model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
    negatives_per_query: int = 3,
    *,
    search_all_languages: bool = True,
    retrieval_mode: str = "dense",
) -> tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    questions = json.loads(Path(ground_truth_path).read_text(encoding="utf-8"))
    dense_model = load_embedding_model(model_name)

    chunk_lookup: Dict[str, Chunk] = {}
    for _, _, chunks in load_indexes(model_name, search_all_languages=search_all_languages):
        for chunk in chunks:
            chunk_id = str(chunk.get("chunk_id", ""))
            if chunk_id and chunk_id not in chunk_lookup:
                chunk_lookup[chunk_id] = chunk

    pos_pairs: List[Dict[str, str]] = []
    neg_pairs: List[Dict[str, str]] = []
    for q in questions:
        relevant_ids = set(q["relevant_chunk_ids"])
        for relevant_id in relevant_ids:
            chunk = chunk_lookup.get(relevant_id)
            if chunk is not None:
                pos_pairs.append({"query": q["question"], "text": str(chunk["text"])})

        hits = search_across_indexes(
            q["question"],
            dense_model,
            model_name,
            top_k=max(10, negatives_per_query + 5),
            search_all_languages=search_all_languages,
            retrieval_mode=retrieval_mode,
        )
        negatives_added = 0
        for hit in hits:
            if hit["chunk_id"] in relevant_ids:
                continue
            neg_pairs.append({"query": q["question"], "text": str(hit["text"])})
            negatives_added += 1  # type: ignore
            if negatives_added >= negatives_per_query:
                break

    return pos_pairs, neg_pairs


def save_reranker_pairs(
    pos_pairs: Iterable[Dict[str, str]],
    neg_pairs: Iterable[Dict[str, str]],
    output_path: Path,
) -> Path:
    rows: List[Dict[str, object]] = []
    for item in pos_pairs:
        rows.append({"label": 1.0, **item})
    for item in neg_pairs:
        rows.append({"label": 0.0, **item})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def finetune_reranker(
    pos_pairs: List[Dict[str, str]],
    neg_pairs: List[Dict[str, str]],
    output_dir: str,
    *,
    model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    epochs: int = 1,
    batch_size: int = 16,
) -> str:
    """Fine-tune cross-encoder with positive and negative pairs."""
    cfg = Config()
    cfg.ensure_dirs()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model = CrossEncoder(model_name, num_labels=1)
    train_examples: List[InputExample] = []
    for p in pos_pairs:
        train_examples.append(InputExample(texts=[p["query"], p["text"]], label=1.0))
    for n in neg_pairs:
        train_examples.append(InputExample(texts=[n["query"], n["text"]], label=0.0))

    if not train_examples:
        raise ValueError("No reranker training examples were created.")

    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
    model.fit(
        train_dataloader=train_dataloader,
        epochs=epochs,
        warmup_steps=min(50, max(1, len(train_dataloader))),
        output_path=str(output_path),
        show_progress_bar=True,
        loss_fct=torch.nn.BCEWithLogitsLoss(),
    )
    model.save(str(output_path))
    log.info("Reranker fine-tuned to %s", output_path)
    return str(output_path)
# ----------------------------------------------------------------------------------------
# END src/reranker.py
# ----------------------------------------------------------------------------------------


# ========================================================================================
# BEGIN src/chain.py
# ========================================================================================
"""RAG chain and LLM integrations."""


import time
from typing import Dict, List, Literal, Optional

import requests  # type: ignore[import-not-found]
from groq import Groq  # type: ignore[import-not-found]

# [monolith] stripped: from src.reranker import CrossEncoderReranker
# [monolith] stripped: from src.ingest import detect_language
# [monolith] stripped: from src.retriever import load_embedding_model, search_across_indexes
# [monolith] stripped: from src.utils import Config, get_env, get_logger

log = get_logger(__name__)

LLMBackend = Literal["ollama", "groq"]


def build_prompt(question: str, chunks: List[Dict[str, object]], lang: str = "tr") -> str:
    context = "\n\n".join([f"[{i+1}] {c['text']}" for i, c in enumerate(chunks)])
    if lang == "en":
        system = (
            "You are an academic assistant. Use the context to answer the question. "
            'If the answer is not in the context, say: "The information is not available."'
        )
        return f"{system}\n\nCONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:"

    system = (
        'Sen akademik bir asistansin. Asagidaki baglami kullanarak soruyu yanitla. '
        'Baglamda cevap yoksa "Bu bilgi mevcut degil" de.'
    )
    return f"{system}\n\nBAGLAM:\n{context}\n\nSORU: {question}\n\nCEVAP:"


def ask_ollama(prompt: str, model_name: Optional[str] = None) -> str:
    base_url = get_env("OLLAMA_BASE_URL", "http://localhost:11434")
    model = model_name or get_env("OLLAMA_MODEL", "mistral")
    url = f"{base_url}/api/generate"
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            resp = requests.post(
                url,
                json={"model": model, "prompt": prompt, "stream": False},
                timeout=300,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "")
        except Exception as exc:
            last_err = exc
            time.sleep(3 * (attempt + 1))
    raise last_err if last_err else RuntimeError("Ollama request failed")


def ask_groq(prompt: str, model_name: str = "llama-3.3-70b-versatile") -> str:
    api_key = get_env("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set")
    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return completion.choices[0].message.content


def answer(
    question: str,
    model_name: str,
    backend: LLMBackend = "ollama",
    rerank: bool = False,
    top_k: int = 5,
    lang: str = "tr",
    index_lang: str | None = None,
    search_all_languages: bool = True,
    retrieval_mode: str = "dense",
    reranker_model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
) -> Dict[str, object]:
    # `lang` controls the answer language. Retrieval can optionally search
    # across all indexes so Turkish questions are not forced into TR-only docs.
    model = load_embedding_model(model_name)

    effective_index_lang = index_lang if index_lang in {"en", "tr"} else None
    effective_search_all = search_all_languages
    if effective_index_lang is None and retrieval_mode in {"hybrid", "lexical"}:
        q_lang = detect_language(question)
        if q_lang in {"en", "tr"}:
            effective_index_lang = q_lang
            effective_search_all = False
    retrieved = search_across_indexes(
        question,
        model,
        model_name,
        top_k=top_k,
        lang=effective_index_lang,
        search_all_languages=effective_search_all,
        retrieval_mode=retrieval_mode,
    )

    if rerank:
        rr = CrossEncoderReranker(reranker_model_name)
        retrieved = rr.rerank(question, retrieved, top_k=min(top_k, 5))

    prompt = build_prompt(question, retrieved, lang=lang)
    if backend == "ollama":
        response = ask_ollama(prompt)
    else:
        response = ask_groq(prompt)

    return {"answer": response, "sources": retrieved}


def summarize(pdf_text: str, backend: LLMBackend = "ollama", lang: str = "tr") -> str:
    cfg = Config()
    parts = split_text_recursive(
        pdf_text,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    summaries: List[str] = []
    for part in parts:
        prompt = build_prompt("Ozetle." if lang == "tr" else "Summarize.", [{"text": part}], lang=lang)
        summaries.append(ask_ollama(prompt) if backend == "ollama" else ask_groq(prompt))
    joined = "\n\n".join(summaries)
    final_prompt = build_prompt(
        "Kisa ozet cikar." if lang == "tr" else "Provide a concise summary.",
        [{"text": joined}],
        lang=lang,
    )
    return ask_ollama(final_prompt) if backend == "ollama" else ask_groq(final_prompt)
# ----------------------------------------------------------------------------------------
# END src/chain.py
# ----------------------------------------------------------------------------------------


# ========================================================================================
# BEGIN src/evaluate.py
# ========================================================================================
"""Evaluation utilities for retrieval and generation."""


import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd  # type: ignore[import-not-found]
from rouge_score import rouge_scorer  # type: ignore

# [monolith] stripped: from src.chain import answer
# [monolith] stripped: from src.reranker import CrossEncoderReranker
# [monolith] stripped: from src.retriever import load_embedding_model, search_across_indexes
# [monolith] stripped: from src.utils import get_logger

log = get_logger(__name__)


def _norm_source_key(source: str, page: int | None) -> str:
    page_num = int(page) if isinstance(page, int) else -1
    return f"{source}::p{page_num}"


def _relevant_keys(q: Dict[str, object]) -> tuple[List[str], str]:
    """Return (relevant_keys, kind). kind is 'chunk_id' or 'source_page'."""
    rel_sources = q.get("relevant_sources")
    if isinstance(rel_sources, list) and rel_sources:
        keys: List[str] = []
        for item in rel_sources:
            if not isinstance(item, dict):
                continue
            src = str(item.get("source", "")).strip()
            page = item.get("page")
            if src:
                key = _norm_source_key(src, page if isinstance(page, int) else None).strip()
                if key:
                    keys.append(key)
        if keys:
            return keys, "source_page"

    rel_ids = q.get("relevant_chunk_ids") or []
    if isinstance(rel_ids, list) and rel_ids:
        # Filter empty ids to prevent "all empty ids match" evaluation artifacts.
        keys = [str(x).strip() for x in rel_ids if isinstance(x, (str, int)) and str(x).strip()]
        return keys, "chunk_id"
    return [], "chunk_id"


def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    if k == 0:
        return 0.0
    top_k = retrieved_ids[:k]  # type: ignore
    hit = sum(1 for x in top_k if x in relevant_ids)
    return hit / k


def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]  # type: ignore
    hit = sum(1 for x in top_k if x in relevant_ids)
    return hit / len(relevant_ids)


def hit_rate_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    return 1.0 if any(x in relevant_ids for x in retrieved_ids[:k]) else 0.0  # type: ignore


def average_precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """Average Precision at K (AP@K) for binary relevance.

    AP@K rewards placing relevant items early in the ranked list.
    If there are no relevant items, AP is defined as 0.0.
    """
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]  # type: ignore
    hit_count = 0
    score = 0.0
    for i, rid in enumerate(top_k, start=1):
        if rid in relevant_ids:
            hit_count += 1  # type: ignore
            score += hit_count / i  # type: ignore
    denom = min(len(relevant_ids), k)
    return score / max(1, denom)  # type: ignore


def ndcg_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """NDCG@K for binary relevance (relevant=1, non-relevant=0)."""
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]  # type: ignore
    dcg = 0.0
    for i, rid in enumerate(top_k, start=1):
        if rid in relevant_ids:
            dcg += 1.0 / math.log2(i + 1)  # type: ignore

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0  # type: ignore


def first_relevant_rank(retrieved_ids: List[str], relevant_ids: List[str]) -> Optional[int]:
    for i, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            return i
    return None


def reciprocal_rank(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    rank = first_relevant_rank(retrieved_ids, relevant_ids)
    if rank is None:
        return 0.0
    return 1.0 / rank


def mean_reciprocal_rank(results: List[List[str]], relevant: List[List[str]]) -> float:
    rr_scores = [reciprocal_rank(retrieved_ids, relevant_ids) for retrieved_ids, relevant_ids in zip(results, relevant)]
    return sum(rr_scores) / max(1, len(rr_scores))


def compute_rouge(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """Compute average ROUGE F1 scores (rouge1/rouge2/rougeL) over a dataset.

    Note: ROUGE measures surface-form overlap; it does not measure faithfulness
    or whether answers are grounded in retrieved context.
    """
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1, r2, rl = 0.0, 0.0, 0.0
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        r1 += scores["rouge1"].fmeasure
        r2 += scores["rouge2"].fmeasure
        rl += scores["rougeL"].fmeasure
    n = max(1, len(predictions))
    return {"rouge1": r1 / n, "rouge2": r2 / n, "rougeL": rl / n}


def benchmark_retrieval(
    questions: List[Dict[str, object]],
    model_name: str,
    top_k: int = 5,
    use_rerank: bool = False,
    *,
    index_lang: str | None = None,
    search_all_languages: bool = True,
    retrieval_mode: str = "dense",
    reranker_model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
) -> pd.DataFrame:
    """Evaluate retrieval against ground-truth relevance annotations.

    Supports two relevance shapes:
    - `relevant_chunk_ids`: exact chunk-id relevance
    - `relevant_sources`: relevance by (source, page) pairs
    """
    model = load_embedding_model(model_name)
    reranker = CrossEncoderReranker(reranker_model_name) if use_rerank else None
    results = []
    retrieved_all: List[List[str]] = []
    relevant_all: List[List[str]] = []

    for q in questions:
        query = str(q["question"])
        q_lang = q.get("language")
        relevant_ids, relevant_kind = _relevant_keys(q)
        # Hybrid / lexical retrieval becomes noisy when mixing languages (BM25 in particular).
        # If the benchmark provides a question language, prefer the matching index unless
        # the caller explicitly pinned index_lang.
        effective_lang = index_lang if isinstance(index_lang, str) else None
        effective_search_all = search_all_languages
        if effective_lang is None and retrieval_mode in {"hybrid", "lexical"} and q_lang in {"en", "tr"}:
            effective_lang = str(q_lang)
            effective_search_all = False
        hits = search_across_indexes(
            query,
            model,
            model_name,
            top_k=top_k,
            lang=effective_lang,
            search_all_languages=effective_search_all,
            retrieval_mode=retrieval_mode,
        )
        if reranker is not None:
            # Keep reranking bounded for latency and to avoid tail noise.
            _reranker = reranker  # help the type checker see this is not None
            hits = _reranker.rerank(query, hits, top_k=min(top_k, 5))  # type: ignore
        if relevant_kind == "source_page":
            retrieved_ids = [
                _norm_source_key(
                    str(h.get("source", "")).strip(),
                    h.get("page") if isinstance(h.get("page"), int) else None,
                ).strip()
                for h in hits
            ]
        else:
            retrieved_ids = [str(h.get("chunk_id", "")).strip() for h in hits]
        # Guard against empty identifiers and duplicates.
        # For `source_page`, multiple chunks from the same (source,page) would otherwise
        # appear as duplicates and artificially inflate AP/NDCG.
        seen: set[str] = set()
        deduped: List[str] = []
        for rid in retrieved_ids:
            if not rid or rid in seen:
                continue
            seen.add(rid)
            deduped.append(rid)
        retrieved_ids = deduped
        relevant_ids = [rid for rid in relevant_ids if isinstance(rid, str) and rid.strip()]
        retrieved_all.append(retrieved_ids)
        relevant_all.append(relevant_ids)
        rank = first_relevant_rank(retrieved_ids, relevant_ids)

        results.append(
            {
                "question": query,
                "question_language": q.get("language"),
                "retrieval_mode": retrieval_mode,
                "relevant_kind": relevant_kind,
                "relevant_count": len(relevant_ids),
                "p@1": precision_at_k(retrieved_ids, relevant_ids, 1),
                "p@3": precision_at_k(retrieved_ids, relevant_ids, 3),
                "p@5": precision_at_k(retrieved_ids, relevant_ids, 5),
                "ap@5": average_precision_at_k(retrieved_ids, relevant_ids, 5),
                "recall@1": recall_at_k(retrieved_ids, relevant_ids, 1),
                "recall@3": recall_at_k(retrieved_ids, relevant_ids, 3),
                "recall@5": recall_at_k(retrieved_ids, relevant_ids, 5),
                "hit@1": hit_rate_at_k(retrieved_ids, relevant_ids, 1),
                "hit@3": hit_rate_at_k(retrieved_ids, relevant_ids, 3),
                "hit@5": hit_rate_at_k(retrieved_ids, relevant_ids, 5),
                "ndcg@5": ndcg_at_k(retrieved_ids, relevant_ids, 5),
                "first_relevant_rank": rank,
                "reciprocal_rank": reciprocal_rank(retrieved_ids, relevant_ids),
            }
        )

    mrr = mean_reciprocal_rank(retrieved_all, relevant_all)
    df = pd.DataFrame(results)
    df["mrr"] = mrr
    return df


def summarize_retrieval(df: pd.DataFrame, model_name: str | None = None) -> pd.DataFrame:
    """Aggregate per-question retrieval metrics into a single-row summary."""
    if df.empty:
        return pd.DataFrame()

    summary = {
        "questions": int(len(df)),
        "p@1": float(df["p@1"].mean()),
        "p@3": float(df["p@3"].mean()),
        "p@5": float(df["p@5"].mean()),
        "map@5": float(df["ap@5"].mean()) if "ap@5" in df.columns else None,
        "recall@1": float(df["recall@1"].mean()),
        "recall@3": float(df["recall@3"].mean()),
        "recall@5": float(df["recall@5"].mean()),
        "hit@1": float(df["hit@1"].mean()),
        "hit@3": float(df["hit@3"].mean()),
        "hit@5": float(df["hit@5"].mean()),
        "ndcg@5": float(df["ndcg@5"].mean()) if "ndcg@5" in df.columns else None,
        "mrr": float(df["reciprocal_rank"].mean()),
        "mean_relevant_count": float(df["relevant_count"].mean()),
    }
    ranks = df["first_relevant_rank"].dropna()
    summary["median_first_relevant_rank"] = float(ranks.median()) if not ranks.empty else None
    if model_name is not None:
        summary["model"] = model_name  # type: ignore[assignment]
    return pd.DataFrame([summary])


def benchmark_generation(questions: List[Dict[str, object]], model_name: str, backend: str = "ollama") -> pd.DataFrame:
    predictions: List[str] = []
    references: List[str] = []
    for q in questions:
        out = answer(
            str(q["question"]),
            model_name=model_name,
            backend=backend,  # type: ignore[arg-type]
            rerank=False,
            top_k=5,
            lang=str(q["language"]),
            search_all_languages=True,
        )
        predictions.append(str(out["answer"]))
        references.append(str(q["reference_answer"]))
    rouge = compute_rouge(predictions, references)
    return pd.DataFrame([rouge])


def run_full_evaluation(
    ground_truth_path: Path,
    model_names: List[str],
    backend: str = "ollama",
) -> Dict[str, pd.DataFrame]:
    with ground_truth_path.open("r", encoding="utf-8") as f:
        questions = json.load(f)

    retrieval_rows: List[pd.DataFrame] = []
    generation_rows: List[pd.DataFrame] = []

    for name in model_names:
        use_rerank = name.endswith("+rerank")
        model_key = name.replace("+rerank", "")
        try:
            r_df = benchmark_retrieval(questions, model_key, top_k=5, use_rerank=use_rerank)
            r_df["model"] = name
            retrieval_rows.append(r_df)
        except Exception as exc:
            log.warning("Retrieval eval skipped for %s: %s", name, exc)

        try:
            g_df = benchmark_generation(questions, model_key, backend=backend)
            g_df["model"] = name
            generation_rows.append(g_df)
        except Exception as exc:
            log.warning("Generation eval skipped for %s: %s", name, exc)

    retrieval_df = pd.concat(retrieval_rows, ignore_index=True) if retrieval_rows else pd.DataFrame()
    generation_df = pd.concat(generation_rows, ignore_index=True) if generation_rows else pd.DataFrame()
    return {"retrieval": retrieval_df, "generation": generation_df}
# ----------------------------------------------------------------------------------------
# END src/evaluate.py
# ----------------------------------------------------------------------------------------


# ========================================================================================
# BEGIN src/ingest.py
# ========================================================================================
"""PDF ingestion and chunking pipeline for AcademIQ."""


import json
import time
import re
from dataclasses import asdict, dataclass
from pathlib import Path
import random
from typing import Dict, Iterable, List, Optional, Tuple

import arxiv  # type: ignore
import fitz  # type: ignore  # PyMuPDF
from langdetect import DetectorFactory, detect  # type: ignore
from langdetect.lang_detect_exception import LangDetectException  # type: ignore

# [monolith] stripped: from src.utils import Config, get_logger

DetectorFactory.seed = 42

log = get_logger(__name__)


@dataclass
class PaperMeta:
    title: str
    abstract: str
    arxiv_id: str
    url: str
    pdf_path: str


def _clean_text(text: str) -> str:
    text = text.replace("\u00ad", "")  # soft hyphen
    text = text.replace("\ufb01", "fi").replace("\ufb02", "fl")
    text = text.replace("-\n", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def fetch_arxiv_papers(query: str, max_results: int = 10, lang: Optional[str] = None) -> List[PaperMeta]:
    """Fetch PDFs from arXiv and store them under data/raw.

    If lang is provided, filters by detected language of title+abstract.
    """
    config = Config()
    config.ensure_dirs()

    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    client = arxiv.Client(page_size=min(10, max_results), delay_seconds=10.0, num_retries=10)

    target_raw_dir = config.raw_dir
    if lang == "en":
        target_raw_dir = config.raw_en_dir
    elif lang == "tr":
        target_raw_dir = config.raw_tr_dir

    metas: List[PaperMeta] = []
    try:
        for result in client.results(search):
            title = result.title.strip()
            abstract = result.summary.strip()
            if lang:
                detected = detect_language(f"{title} {abstract}")
                if detected != lang:
                    continue

            filename = f"{result.get_short_id()}.pdf".replace("/", "_")
            pdf_path = target_raw_dir / filename
            if not pdf_path.exists():
                downloaded = False
                for attempt in range(3):
                    try:
                        result.download_pdf(dirpath=str(target_raw_dir), filename=filename)
                        downloaded = True
                        break
                    except Exception as exc:  # pragma: no cover - network related
                        log.warning("PDF download failed (%s) attempt %d/3: %s", filename, attempt + 1, exc)
                        time.sleep(5 * (attempt + 1))
                        if pdf_path.exists():
                            try:
                                pdf_path.unlink()
                            except OSError:
                                pass
                if not downloaded:
                    log.error("Skipping %s after repeated download failures.", filename)
                    continue

            meta = PaperMeta(
                title=title,
                abstract=abstract,
                arxiv_id=result.get_short_id(),
                url=result.entry_id,
                pdf_path=str(pdf_path),
            )
            metas.append(meta)
            time.sleep(3)
    except arxiv.HTTPError as exc:
        log.warning("arXiv API error: %s. Returning partial results.", exc)

    if metas:
        metadata_path = config.raw_dir / "metadata.jsonl"
        with metadata_path.open("a", encoding="utf-8") as f:
            for meta in metas:
                f.write(json.dumps(asdict(meta), ensure_ascii=False) + "\n")  # type: ignore[arg-type]

    log.info("Fetched %d papers from arXiv.", len(metas))
    return metas


def parse_pdf(pdf_path: Path) -> List[Tuple[int, str]]:
    """Extract text from a PDF, returning page-indexed text."""
    pages: List[Tuple[int, str]] = []
    with fitz.open(pdf_path) as doc:
        for idx in range(len(doc)):
            page = doc[idx]
            text = _clean_text(page.get_text("text"))
            if text:
                pages.append((idx + 1, text))
    return pages


def detect_language(text: str) -> str:
    """Detect language and return 'tr', 'en', or 'unknown'."""
    try:
        lang = detect(text)
    except LangDetectException:
        return "unknown"
    if lang.startswith("tr"):
        return "tr"
    if lang.startswith("en"):
        return "en"
    return "unknown"


def chunk_document(text: str, chunk_size: int, overlap: int) -> List[str]:
    return split_text_recursive(
        text,
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def _load_metadata_map(metadata_path: Path) -> Dict[str, PaperMeta]:
    if not metadata_path.exists():
        return {}
    mapping: Dict[str, PaperMeta] = {}
    with metadata_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            meta = PaperMeta(**obj)
            # Support both legacy absolute paths and reorganized raw/en|tr paths.
            mapping[obj["pdf_path"]] = meta
            try:
                mapping[Path(obj["pdf_path"]).name] = meta
            except Exception:
                pass
    return mapping


def backfill_arxiv_metadata(
    raw_dir: Path,
    *,
    sleep_seconds: float = 0.2,
) -> int:
    """Backfill metadata.jsonl rows for arXiv PDFs that are missing metadata."""
    cfg = Config()
    cfg.ensure_dirs()

    metadata_map = _load_metadata_map(cfg.raw_dir / "metadata.jsonl")
    missing_ids: List[tuple[Path, str]] = []
    for pdf_path in sorted(Path(raw_dir).glob("*.pdf")):
        if str(pdf_path) in metadata_map or pdf_path.name in metadata_map:
            continue
        stem = pdf_path.stem
        if re.fullmatch(r"\d{4}\.\d{4,5}v\d+", stem) or re.fullmatch(r"[a-z\-]+(?:\.[A-Z]{2})?\/\d{7}v\d+", stem):
            missing_ids.append((pdf_path, stem))

    if not missing_ids:
        return 0

    written = 0
    with (cfg.raw_dir / "metadata.jsonl").open("a", encoding="utf-8") as f:
        for pdf_path, arxiv_id in missing_ids:
            try:
                search = arxiv.Search(id_list=[arxiv_id])
                client = arxiv.Client(page_size=1, delay_seconds=3.0, num_retries=3)
                results = list(client.results(search))
            except Exception as exc:  # pragma: no cover - network related
                log.warning("arXiv metadata fetch failed for %s: %s", arxiv_id, exc)
                continue

            if not results:
                continue

            result = results[0]
            meta = PaperMeta(
                title=result.title.strip(),
                abstract=result.summary.strip(),
                arxiv_id=result.get_short_id(),
                url=result.entry_id,
                pdf_path=str(pdf_path.resolve()),
            )
            f.write(json.dumps(asdict(meta), ensure_ascii=False) + "\n")  # type: ignore[arg-type]
            written += 1  # type: ignore
            if sleep_seconds:
                time.sleep(sleep_seconds)

    log.info("Backfilled %d arXiv metadata rows from %s", written, raw_dir)
    return written


def build_training_pairs(chunks_dir: Path) -> Path:
    """Create (title, abstract, language) positive pairs for contrastive training."""
    config = Config()
    pairs: List[Dict[str, str]] = []
    # chunks_dir may be a flat folder or include lang subfolders (en/tr).
    for chunk_file in chunks_dir.rglob("*_chunks.json"):
        with chunk_file.open("r", encoding="utf-8") as f:
            chunks = json.load(f)
        if not chunks:
            continue
        title = chunks[0].get("title")
        abstract = chunks[0].get("abstract")
        language = chunks[0].get("language", "unknown")
        if title and abstract:
            pairs.append({"title": title, "abstract": abstract, "language": language})

    output_path = config.data_dir / "training_pairs.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(pairs, f, ensure_ascii=False, indent=2)

    log.info("Saved %d training pairs to %s", len(pairs), output_path)
    return output_path


def split_training_pairs(
    pairs_path: Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, Path]:
    """Split training pairs into train/val/test JSON files."""
    with pairs_path.open("r", encoding="utf-8") as f:
        pairs = json.load(f)

    rng = random.Random(seed)
    rng.shuffle(pairs)

    n_total = len(pairs)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val

    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train : n_train + n_val]
    test_pairs = pairs[n_train + n_val :]

    config = Config()
    train_path = config.data_dir / "training_pairs_train.json"
    val_path = config.data_dir / "training_pairs_val.json"
    test_path = config.data_dir / "training_pairs_test.json"

    for path, data in [
        (train_path, train_pairs),
        (val_path, val_pairs),
        (test_path, test_pairs),
    ]:
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    log.info("Split pairs: train=%d val=%d test=%d", len(train_pairs), len(val_pairs), len(test_pairs))
    return {"train": train_path, "val": val_path, "test": test_path}


def run_pipeline(
    pdf_dir: Path,
    output_dir: Path,
    *,
    lang_filter: Optional[str] = None,
    split_output_by_lang: bool = True,
    include_unknown: bool = False,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    max_pdfs: int | None = None,
) -> List[Path]:
    """Run full pipeline on PDFs, producing chunk JSON files.

    If split_output_by_lang is True, chunks are written under:
      - {output_dir}/en
      - {output_dir}/tr
      - (optionally) {output_dir}/unknown

    If lang_filter is provided ("en" or "tr"), only that language is ingested.
    """
    # Ingestion pipeline:
    # - iterate PDFs under `pdf_dir`
    # - extract per-page text with PyMuPDF
    # - detect language (tr/en/unknown) from concatenated content
    # - chunk per-page text with a recursive splitter
    # - write chunk JSONs (optionally split into output_dir/{lang}/)
    config = Config()
    config.ensure_dirs()
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_map = _load_metadata_map(config.raw_dir / "metadata.jsonl")
    # Allow overriding chunking hyperparameters at call-site (useful for grid search).
    effective_chunk_size = int(chunk_size) if isinstance(chunk_size, int) and chunk_size > 0 else int(config.chunk_size)
    effective_chunk_overlap = (
        int(chunk_overlap) if isinstance(chunk_overlap, int) and chunk_overlap >= 0 else int(config.chunk_overlap)
    )

    written: List[Path] = []
    # pdf_dir may be raw/ or raw/en etc.
    processed = 0
    for pdf_path in Path(pdf_dir).rglob("*.pdf"):
        if isinstance(max_pdfs, int) and max_pdfs > 0 and processed >= max_pdfs:
            break
        # 1) Extract text
        pages = parse_pdf(pdf_path)
        if not pages:
            log.warning("No text extracted from %s", pdf_path)
            continue

        # 2) Detect language from full text (heuristic, but good enough for routing).
        full_text = " ".join(text for _, text in pages)
        language = detect_language(full_text)
        if lang_filter and language != lang_filter:
            continue
        if language == "unknown" and not include_unknown:
            continue

        # 3) Attach best-effort metadata (title/abstract) if we have it.
        meta = metadata_map.get(str(pdf_path)) or metadata_map.get(pdf_path.name)
        title = meta.title if meta else None
        abstract = meta.abstract if meta else None

        # 4) Chunk per page so we keep a stable `page` field for evaluation/citations.
        chunks_out: List[Dict[str, object]] = []
        chunk_index = 0
        for page_num, page_text in pages:
            for chunk in chunk_document(page_text, effective_chunk_size, effective_chunk_overlap):
                chunk_id = f"{pdf_path.stem}_{chunk_index:04d}"
                chunks_out.append(
                    {
                        "chunk_id": chunk_id,
                        "text": chunk,
                        "source": str(pdf_path),
                        "language": language,
                        "page": page_num,
                        "chunk_index": chunk_index,
                        "title": title,
                        "abstract": abstract,
                    }
                )
                chunk_index += 1  # type: ignore

        out_base = output_dir
        if split_output_by_lang:
            out_base = output_dir / language
            out_base.mkdir(parents=True, exist_ok=True)
        out_path = out_base / f"{pdf_path.stem}_chunks.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(chunks_out, f, ensure_ascii=False, indent=2)

        written.append(out_path)
        log.info("Wrote %d chunks to %s", len(chunks_out), out_path)
        processed += 1  # type: ignore

    return written


if __name__ == "__main__":
    pass
# ----------------------------------------------------------------------------------------
# END src/ingest.py
# ----------------------------------------------------------------------------------------


# ========================================================================================
# BEGIN src/ingest_watch.py
# ========================================================================================
"""Watch raw PDF folder and incrementally ingest new files."""


import json
import time
from pathlib import Path
from typing import Dict, List, Set

import re
import fitz  # PyMuPDF  # type: ignore[import-not-found]
from langdetect import DetectorFactory, detect  # type: ignore[import-not-found]
from langdetect.lang_detect_exception import LangDetectException  # type: ignore[import-not-found]

# [monolith] stripped: from src.ingest import _load_metadata_map
# [monolith] stripped: from src.utils import Config, get_logger

DetectorFactory.seed = 42

log = get_logger(__name__)


def _load_processed(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    try:
        return set(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return set()


def _save_processed(path: Path, items: Set[str]) -> None:
    path.write_text(json.dumps(sorted(items), ensure_ascii=False, indent=2), encoding="utf-8")


def _parse_pdf(pdf_path: Path) -> List[tuple[int, str]]:
    pages: List[tuple[int, str]] = []
    with fitz.open(pdf_path) as doc:
        for idx in range(len(doc)):
            page = doc[idx]
            text = _clean_text(page.get_text("text"))
            if text:
                pages.append((idx + 1, text))
    return pages


def _detect_language(text: str) -> str:
    try:
        lang = detect(text)
    except LangDetectException:
        return "unknown"
    if lang.startswith("tr"):
        return "tr"
    if lang.startswith("en"):
        return "en"
    return "unknown"


def _simple_chunk(text: str, chunk_size: int, overlap: int) -> List[str]:
    # Split on paragraphs/sentences roughly, then merge to chunk_size
    parts = re.split(r"(\n\n+|\\n|\\. )", text)
    tokens: List[str] = []
    out: List[str] = []
    cur = ""
    for p in parts:
        if not p:
            continue
        if len(cur) + len(p) <= chunk_size:
            cur += p
        else:
            if cur:
                out.append(cur.strip())
            # overlap handling: keep tail
            tail = cur[-overlap:] if overlap > 0 else ""
            cur = (tail + p).strip()
    if cur:
        out.append(cur.strip())
    return out


def _process_pdf(pdf_path: Path, cfg: Config, metadata_map: Dict[str, PaperMeta]) -> Path | None:
    pages = _parse_pdf(pdf_path)
    if not pages:
        log.warning("No text extracted from %s", pdf_path)
        return None

    full_text = " ".join(text for _, text in pages)
    language = _detect_language(full_text)

    meta: PaperMeta | None = metadata_map.get(str(pdf_path)) or metadata_map.get(pdf_path.name)
    title = meta.title if meta else None
    abstract = meta.abstract if meta else None

    chunks_out: List[Chunk] = []
    chunk_index = 0
    for page_num, page_text in pages:
        for chunk in _simple_chunk(page_text, cfg.chunk_size, cfg.chunk_overlap):
            chunk_id = f"{pdf_path.stem}_{chunk_index:04d}"
            chunks_out.append(
                {
                    "chunk_id": chunk_id,
                    "text": chunk,
                    "source": str(pdf_path),
                    "language": language,
                    "page": page_num,
                    "chunk_index": chunk_index,
                    "title": title,
                    "abstract": abstract,
                }
            )
            chunk_index += 1  # type: ignore

    out_base = cfg.chunks_dir / language
    out_base.mkdir(parents=True, exist_ok=True)
    out_path = out_base / f"{pdf_path.stem}_chunks.json"
    out_path.write_text(json.dumps(chunks_out, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Wrote %d chunks to %s", len(chunks_out), out_path)
    return out_path


def watch(interval: int = 60, rebuild_every: int = 10) -> None:
    cfg = Config()
    cfg.ensure_dirs()

    processed_path = cfg.data_dir / "processed_pdfs.json"
    processed = _load_processed(processed_path)

    metadata_map = _load_metadata_map(cfg.raw_dir / "metadata.jsonl")

    since_rebuild = 0

    while True:
        pdfs = list(cfg.raw_dir.rglob("*.pdf"))
        # Track relative paths so en/tr subfolders don't collide.
        new = [p for p in pdfs if str(p.relative_to(cfg.raw_dir)) not in processed]
        if new:
            log.info("Found %d new PDFs", len(new))
        for pdf in new:
            out = _process_pdf(pdf, cfg, metadata_map)
            processed.add(str(pdf.relative_to(cfg.raw_dir)))
            if out:
                since_rebuild += 1  # type: ignore
            _save_processed(processed_path, processed)

            if since_rebuild >= rebuild_every:
                # rebuild training pairs and splits periodically
# [monolith] stripped:                 from src.ingest import build_training_pairs, split_training_pairs

                pairs_path = build_training_pairs(cfg.chunks_dir)
                split_training_pairs(pairs_path)
                since_rebuild = 0

        time.sleep(interval)


if __name__ == "__main__":
    pass
# ----------------------------------------------------------------------------------------
# END src/ingest_watch.py
# ----------------------------------------------------------------------------------------


# ========================================================================================
# BEGIN src/download_batch.py
# ========================================================================================
"""Background batch downloader for English arXiv PDFs."""


import time
import argparse
from pathlib import Path
from typing import Iterable, List

# [monolith] stripped: from src.ingest import fetch_arxiv_papers
# [monolith] stripped: from src.utils import Config, get_logger

log = get_logger(__name__)


DEFAULT_QUERIES: List[str] = [
    "machine learning",
    "natural language processing",
    "information retrieval",
    "question answering",
    "retrieval augmented generation",
    "summarization",
    "document ranking",
    "citation analysis",
    "scientific document understanding",
    "multilingual retrieval",
    "dense retrieval",
    "long document question answering",
]


def count_pdfs(raw_dir: Path) -> int:
    return len(list(raw_dir.glob("*.pdf")))


def run_batch(
    target: int = 300,
    sleep_seconds: int = 30,
    *,
    queries: Iterable[str] | None = None,
    batch_size: int = 10,
) -> None:
    cfg = Config()
    cfg.ensure_dirs()

    query_list = list(queries or DEFAULT_QUERIES)

    q_idx = 0
    while count_pdfs(cfg.raw_en_dir) < target:
        query = query_list[q_idx % len(query_list)]
        log.info("Fetching batch for query=%s", query)
        fetch_arxiv_papers(query=query, max_results=batch_size, lang="en")
        q_idx += 1
        log.info("Current EN PDF count: %d / %d", count_pdfs(cfg.raw_en_dir), target)
        time.sleep(sleep_seconds)


if __name__ == "__main__":
    pass
# ----------------------------------------------------------------------------------------
# END src/download_batch.py
# ----------------------------------------------------------------------------------------


# ========================================================================================
# BEGIN src/openalex_download.py
# ========================================================================================
"""OpenAlex PDF downloader and metadata backfill utilities."""


import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Set

import requests  # type: ignore[import-not-found]  # noqa: F811

# [monolith] stripped: from src.utils import Config, get_logger

log = get_logger(__name__)


def _load_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _openalex_safe_filename(url: str, fallback_id: str) -> str:
    # OpenAlex PDF URLs can be unstable; use a stable ID-based filename.
    name = fallback_id.replace("/", "_")
    return f"openalex_{name}.pdf"


def _raw_metadata_path(cfg: Config) -> Path:
    return cfg.raw_dir / "metadata.jsonl"


def _load_existing_metadata_names(cfg: Config) -> Set[str]:
    names: Set[str] = set()
    path = _raw_metadata_path(cfg)
    if not path.exists():
        return names
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                names.add(Path(obj["pdf_path"]).name)
            except Exception:
                continue
    return names


def _abstract_from_inverted_index(inv: Dict[str, List[int]] | None) -> str:
    if not inv:
        return ""
    words_by_pos: Dict[int, str] = {}
    for word, positions in inv.items():
        for pos in positions:
            words_by_pos[int(pos)] = word
    return " ".join(words_by_pos[pos] for pos in sorted(words_by_pos))


def _build_metadata_row(work: dict, pdf_path: Path) -> dict:
    work_id = str(work.get("id", "")).split("/")[-1] or pdf_path.stem.replace("openalex_", "")
    primary = work.get("primary_location") or {}
    open_access = work.get("open_access") or {}
    landing_url = primary.get("landing_page_url") or open_access.get("oa_url") or work.get("id", "")
    title = work.get("title") or work_id
    abstract = _abstract_from_inverted_index(work.get("abstract_inverted_index"))
    return {
        "title": title,
        "abstract": abstract,
        "arxiv_id": work_id,
        "url": landing_url,
        "pdf_path": str(pdf_path.resolve()),
    }


def _append_raw_metadata_row(cfg: Config, row: dict) -> None:
    path = _raw_metadata_path(cfg)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def download_openalex_pdfs(
    target: int = 100,
    per_page: int = 25,
    sleep_seconds: int = 3,
    *,
    max_new: int | None = None,
    state_path: Path | None = None,
) -> int:
    """Download Turkish PDFs from OpenAlex (OA fulltext) into `data/raw/tr`.

    Strategy:
    - Cursor-based pagination over OpenAlex `works`
    - Filter: language=tr + has_fulltext + open_access.is_oa
    - Persist cursor in a small JSON state file to resume long runs
    - Write best-effort metadata rows to `data/raw/metadata.jsonl`
    """
    cfg = Config()
    cfg.ensure_dirs()

    raw_dir: Path = cfg.raw_tr_dir
    existing = {p.name for p in raw_dir.glob("*.pdf")}
    metadata_names = _load_existing_metadata_names(cfg)

    base = "https://api.openalex.org/works"
    cursor = "*"
    if state_path is not None:
        st = _load_state(state_path)
        cursor = str(st.get("openalex_cursor", cursor))

    session = requests.Session()
    session.headers.update({"User-Agent": "AcademIQ/0.1"})

    downloaded = 0
    while len(existing) < target:
        if max_new is not None and downloaded >= max_new:  # type: ignore
            break
        params = {
            "filter": "language:tr,has_fulltext:true,open_access.is_oa:true",
            "per_page": per_page,
            "cursor": cursor,
        }
        try:
            resp = session.get(base, params=params, timeout=20)  # type: ignore
            resp.raise_for_status()
        except Exception as exc:
            log.warning("OpenAlex request failed: %s", exc)
            time.sleep(5)
            continue

        data = resp.json()
        results: List[dict] = data.get("results", [])
        cursor = data.get("meta", {}).get("next_cursor")
        if state_path is not None and cursor:
            _save_state(Path(state_path), {"openalex_cursor": cursor})  # type: ignore
        if not results:
            log.info("No results returned; stopping.")
            break

        for work in results:
            if len(existing) >= target:
                break
            if max_new is not None and downloaded >= max_new:  # type: ignore
                break

            oa = work.get("open_access", {})
            pdf_url = None
            primary = work.get("primary_location") or {}
            if primary:
                pdf_url = primary.get("pdf_url") or primary.get("landing_page_url")
            if not pdf_url and oa:
                pdf_url = oa.get("oa_url")

            if not pdf_url:
                continue

            openalex_id = work.get("id", "unknown")
            filename = _openalex_safe_filename(pdf_url, str(openalex_id).split("/")[-1])
            out_path = raw_dir / filename
            if filename not in existing:
                try:
                    pdf = session.get(pdf_url, timeout=30, allow_redirects=True)
                    pdf.raise_for_status()
                    if "pdf" not in (pdf.headers.get("Content-Type", "").lower()):
                        continue
                    out_path.write_bytes(pdf.content)
                    existing.add(filename)
                    downloaded += 1  # type: ignore
                    log.info("Downloaded: %s", out_path)
                except Exception as exc:
                    log.warning("PDF download failed %s: %s", pdf_url, exc)
                    time.sleep(sleep_seconds)
                    continue

            # Metadata is appended once per file (idempotent by filename).
            if filename not in metadata_names:
                _append_raw_metadata_row(cfg, _build_metadata_row(work, out_path))
                metadata_names.add(filename)

            time.sleep(sleep_seconds)

        if not cursor:
            break

    return downloaded


def _iter_openalex_dirs(cfg: Config, roots: Iterable[Path] | None = None) -> List[Path]:
    if roots is None:
        return [cfg.raw_tr_dir, cfg.raw_en_dir]
    return [Path(root) for root in roots]


def backfill_openalex_metadata(
    sleep_seconds: float = 0.2,
    *,
    roots: Iterable[Path] | None = None,
) -> int:
    cfg = Config()
    cfg.ensure_dirs()

    metadata_names = _load_existing_metadata_names(cfg)
    session = requests.Session()
    session.headers.update({"User-Agent": "AcademIQ/0.1"})

    written = 0
    for raw_dir in _iter_openalex_dirs(cfg, roots=roots):
        if not raw_dir.exists():
            continue

        for pdf_path in sorted(raw_dir.glob("openalex_*.pdf")):
            if pdf_path.name in metadata_names:
                continue

            work_id = pdf_path.stem.replace("openalex_", "")
            try:
                resp = session.get(f"https://api.openalex.org/works/{work_id}", timeout=20)
                resp.raise_for_status()
                work = resp.json()
            except Exception as exc:
                log.warning("OpenAlex metadata fetch failed for %s: %s", work_id, exc)
                continue

            row = _build_metadata_row(work, pdf_path)
            _append_raw_metadata_row(cfg, row)
            metadata_names.add(pdf_path.name)
            written += 1  # type: ignore
            if sleep_seconds:
                time.sleep(sleep_seconds)

    log.info("Backfilled %d OpenAlex metadata rows.", written)
    return written


if __name__ == "__main__":
    pass
# ----------------------------------------------------------------------------------------
# END src/openalex_download.py
# ----------------------------------------------------------------------------------------


# ========================================================================================
# BEGIN src/dergipark_download.py
# ========================================================================================
"""DergiPark PDF downloader (TR papers)."""


import json
import re
import time
from pathlib import Path
from typing import Iterable, List, Set

import requests  # type: ignore[import-not-found]  # noqa: F811
from bs4 import BeautifulSoup  # type: ignore[import-not-found]
from urllib.parse import quote

# [monolith] stripped: from src.utils import Config, get_logger

log = get_logger(__name__)


def _dergipark_safe_filename(url: str) -> str:
    m = re.search(r"article-file/(\d+)", url)
    if m:
        return f"dergipark_{m.group(1)}.pdf"
    return "dergipark_unknown.pdf"


def _search_urls(queries: Iterable[str], pages: int = 3) -> List[str]:
    urls = []
    for q in queries:
        base = "https://dergipark.org.tr/tr/search?q=" + quote(q)
        urls.append(base)
        for p in range(2, pages + 1):
            urls.append(base + f"&page={p}")
    return urls


def _extract_article_links(html: str) -> Set[str]:
    soup = BeautifulSoup(html, "html.parser")
    links: Set[str] = set()
    # Only keep actual article pages: /tr/pub/{journal}/article/{id}
    article_re = re.compile(r"/tr/pub/[^/]+/article/\\d+")
    for a in soup.find_all("a", href=True):
        href = str(a.get("href", "")).strip()
        if "/tr/pub/" in href and article_re.search(href):
            if href.startswith("/"):
                href = "https://dergipark.org.tr" + href
            # normalize accidental double domain
            href = href.replace("https://dergipark.org.tr//dergipark.org.tr", "https://dergipark.org.tr")
            links.add(href.split("#")[0])
    return links


def _extract_pdf_link(html: str) -> str | None:
    soup = BeautifulSoup(html, "html.parser")
    for a in soup.find_all("a", href=True):
        href = str(a.get("href", "")).strip()
        if "article-file" in href:
            if href.startswith("/"):
                href = "https://dergipark.org.tr" + href
            return href
    # fallback: look for data-article-file-id
    m = re.search(r"article-file/(\d+)", html)
    if m:
        return "https://dergipark.org.tr/download/article-file/" + m.group(1)
    return None


def _extract_pdf_links(html: str) -> Set[str]:
    links: Set[str] = set()
    for m in re.findall(r"https?://[^\\s\"']*download/article-file/\\d+", html):
        links.add(m)
    for m in re.findall(r"/download/article-file/\\d+", html):
        links.add("https://dergipark.org.tr" + m)
    return links


# Reuse shared `_raw_metadata_path` + `_append_raw_metadata_row` from the OpenAlex downloader section.
def _extract_title_abstract(html: str) -> tuple[str | None, str | None]:
    soup = BeautifulSoup(html, "html.parser")

    def _content(name: str, attr: str = "name") -> str | None:
        tag = soup.find("meta", attrs={attr: name})
        if tag and tag.get("content"):
            return str(tag["content"]).strip()
        return None

    title = (
        _content("citation_title")
        or _content("og:title", attr="property")
        or (soup.title.string.strip() if soup.title and soup.title.string else None)
    )
    abstract = (
        _content("citation_abstract")
        or _content("description")
        or _content("og:description", attr="property")
    )
    return title, abstract


def download_dergipark_pdfs(
    target: int = 100,
    sleep_seconds: int = 5,
    pages: int = 5,
    *,
    max_new: int | None = None,
    queries: List[str] | None = None,
) -> int:
    """Download Turkish PDFs from DergiPark search results into `data/raw/tr`.

    Notes:
    - DergiPark does not provide a stable public API; scraping may break.
    - We try both direct PDF links on the search results page and per-article pages.
    - When possible, we extract title/abstract and write to `metadata.jsonl`.
    """
    cfg = Config()
    cfg.ensure_dirs()

    query_list = queries or [
        "doğal dil işleme",
        "makine öğrenmesi",
        "derin öğrenme",
        "bilgi erişim",
        "soru cevaplama",
        "özetleme",
        "bilgi getirme",
        "metin madenciliği",
    ]

    raw_dir: Path = cfg.raw_tr_dir
    existing = {p.name for p in raw_dir.glob("*.pdf")}
    downloaded = 0

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
        }
    )

    for search_url in _search_urls(query_list, pages=pages):
        if len(existing) >= target:
            break
        if max_new is not None and downloaded >= max_new:  # type: ignore
            break
        log.info("Searching DergiPark: %s", search_url)
        try:
            resp = session.get(search_url, timeout=20)
            resp.raise_for_status()
        except Exception as exc:
            log.warning("Search failed: %s", exc)
            continue

        article_links = _extract_article_links(resp.text)
        pdf_links = _extract_pdf_links(resp.text)
        log.info("Found %d article links, %d pdf links on page.", len(article_links), len(pdf_links))

        if not article_links and not pdf_links:
            dbg = (cfg.evaluation_dir / "dergipark_debug").resolve()
            dbg.mkdir(parents=True, exist_ok=True)
            fname = re.sub(r"[^a-zA-Z0-9]+", "_", search_url)[:120]  # type: ignore
            (dbg / f"{fname}.html").write_text(resp.text, encoding="utf-8")

        # First try direct PDF links found on search page (fast path)
        for pdf_url in pdf_links:
            if len(existing) >= target:
                break
            if max_new is not None and downloaded >= max_new:  # type: ignore
                break
            filename = _dergipark_safe_filename(pdf_url)
            if filename in existing:
                continue
            try:
                pdf = session.get(pdf_url, timeout=30)
                pdf.raise_for_status()
                out_path = raw_dir / filename
                out_path.write_bytes(pdf.content)
                existing.add(filename)
                downloaded += 1  # type: ignore
                log.info("Downloaded: %s", out_path)
            except Exception as exc:
                log.warning("PDF download failed %s: %s", pdf_url, exc)

            time.sleep(sleep_seconds)
        # Then try article pages -> find a PDF link + extract metadata
        for article_url in article_links:
            if len(existing) >= target:
                break
            if max_new is not None and downloaded >= max_new:
                break
            try:
                page = session.get(article_url, timeout=20)
                page.raise_for_status()
            except Exception as exc:
                log.warning("Article fetch failed %s: %s", article_url, exc)
                continue

            pdf_url = _extract_pdf_link(page.text)
            if not pdf_url:
                continue

            filename = _dergipark_safe_filename(pdf_url)
            if filename in existing:
                continue

            title, abstract = _extract_title_abstract(page.text)

            try:
                pdf = session.get(pdf_url, timeout=30)
                pdf.raise_for_status()
                out_path = raw_dir / filename
                out_path.write_bytes(pdf.content)
                existing.add(filename)
                downloaded += 1
                log.info("Downloaded: %s", out_path)
                if title or abstract:
                    _append_raw_metadata_row(
                        cfg,
                        {
                            "title": title or filename,
                            "abstract": abstract or "",
                            "arxiv_id": filename.replace(".pdf", ""),
                            "url": article_url,
                            "pdf_path": str(out_path.resolve()),
                        },
                    )
            except Exception as exc:
                log.warning("PDF download failed %s: %s", pdf_url, exc)

            time.sleep(sleep_seconds)

    return downloaded


if __name__ == "__main__":
    pass
# ----------------------------------------------------------------------------------------
# END src/dergipark_download.py
# ----------------------------------------------------------------------------------------


# ========================================================================================
# BEGIN src/build_lang_indexes.py
# ========================================================================================
"""Build separate FAISS indexes for TR and EN chunks."""


import argparse
from typing import Dict, List

# [monolith] stripped: from src.retriever import build_index, load_chunks, load_embedding_model
# [monolith] stripped: from src.utils import Config, get_logger

log = get_logger(__name__)


def _filter_by_lang(chunks: List[Dict[str, object]], lang: str) -> List[Dict[str, object]]:
    return [c for c in chunks if c.get("language") == lang]


def build_lang_indexes(model_name: str, batch_size: int = 32) -> None:
    cfg = Config()
    cfg.ensure_dirs()

    # Prefer the lang-split chunk folders if they exist and have data.
    en_chunks: List[Dict[str, object]] = []
    tr_chunks: List[Dict[str, object]] = []

    if cfg.chunks_en_dir.exists():
        en_chunks = load_chunks(cfg.chunks_en_dir)
    if cfg.chunks_tr_dir.exists():
        tr_chunks = load_chunks(cfg.chunks_tr_dir)

    if not en_chunks and not tr_chunks:
        all_chunks = load_chunks(cfg.chunks_dir)
        tr_chunks = _filter_by_lang(all_chunks, "tr")
        en_chunks = _filter_by_lang(all_chunks, "en")

    log.info("TR chunks: %d | EN chunks: %d", len(tr_chunks), len(en_chunks))

    model = load_embedding_model(model_name)

    if tr_chunks:
        build_index(tr_chunks, model, f"{model_name}_tr", batch_size=batch_size)
    else:
        log.warning("No TR chunks found. Skipping TR index.")

    if en_chunks:
        build_index(en_chunks, model, f"{model_name}_en", batch_size=batch_size)
    else:
        log.warning("No EN chunks found. Skipping EN index.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="paraphrase-multilingual-MiniLM-L12-v2")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    build_lang_indexes(args.model, batch_size=args.batch_size)


if __name__ == "__main__":
    # Kept for backwards-compatibility with older docs, but the monolith now
    # uses a single CLI entrypoint at the end of the file.
    pass
# ----------------------------------------------------------------------------------------
# END src/build_lang_indexes.py
# ----------------------------------------------------------------------------------------


# ========================================================================================
# BEGIN src/encoder.py
# ========================================================================================
"""Transformer encoder from scratch for sentence embeddings."""


import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch  # type: ignore[import-not-found]  # noqa: F811
from torch import nn  # type: ignore[import-not-found]
from torch.nn import functional as F  # type: ignore[import-not-found]

# [monolith] stripped: from src.utils import Config, get_logger

log = get_logger(__name__)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int, learnable: bool = False) -> None:
        super().__init__()
        self.learnable = learnable
        if learnable:
            self.pe = nn.Embedding(max_len, d_model)
        else:
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        bsz, seq_len, _ = x.size()
        if self.learnable:
            positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(bsz, seq_len)
            return self.pe(positions)
        return self.pe[:seq_len, :].unsqueeze(0).expand(bsz, seq_len, -1)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.size()
        x = x.view(bsz, seq_len, self.n_heads, self.head_dim)
        return x.transpose(1, 2)  # (B, H, T, D)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self._shape(self.q_proj(x))
        k = self._shape(self.k_proj(x))
        v = self._shape(self.v_proj(x))

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_mask is not None:
            if attn_mask.dim() == 2:
                attn_mask = attn_mask[:, None, None, :]
            scores = scores.masked_fill(attn_mask == 0, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, v)
        context = context.transpose(1, 2).contiguous().view(x.size(0), x.size(1), self.d_model)
        out = self.out_proj(context)
        return out, attn


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Pre-norm
        attn_out, _ = self.attn(self.norm1(x), attn_mask=attn_mask)  # type: ignore
        x = x + self.dropout(attn_out)
        ff_out = self.ff(self.norm2(x))  # type: ignore
        x = x + self.dropout(ff_out)
        return x


class SentenceEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        max_seq_len: int,
        dropout: float,
        learnable_pe: bool = False,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = PositionalEncoding(d_model, max_seq_len, learnable=learnable_pe)
        self.layers = nn.ModuleList(
            [TransformerEncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        x = x + self.pos(x)  # type: ignore
        for layer in self.layers:
            x = layer(x, attn_mask=attention_mask)
        x = self.norm(x)
        # Mean pooling with mask
        mask = attention_mask.unsqueeze(-1).float()
        summed = (x * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / denom
        pooled = F.normalize(pooled, p=2, dim=1)
        return pooled


class ContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        # z1, z2: (B, D), assumed normalized
        logits = torch.matmul(z1, z2.transpose(0, 1)) / self.temperature
        labels = torch.arange(z1.size(0), device=z1.device)
        loss_a = F.cross_entropy(logits, labels)
        loss_b = F.cross_entropy(logits.transpose(0, 1), labels)
        return (loss_a + loss_b) / 2.0


if __name__ == "__main__":
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceEncoder(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        d_ff=cfg.d_ff,
        max_seq_len=cfg.max_seq_len,
        dropout=cfg.dropout,
    ).to(device)
    log.info("Encoder ready on %s with %d params", device, sum(p.numel() for p in model.parameters()))
# ----------------------------------------------------------------------------------------
# END src/encoder.py
# ----------------------------------------------------------------------------------------


# ========================================================================================
# BEGIN src/train.py
# ========================================================================================
"""Training pipeline for contrastive sentence encoder."""


import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, List

import torch  # type: ignore[import-not-found]  # noqa: F811
from torch import nn  # type: ignore[import-not-found]
from torch.amp import GradScaler, autocast  # type: ignore[import-not-found]
from torch.nn.utils import clip_grad_norm_  # type: ignore[import-not-found]
from torch.utils.data import DataLoader, Dataset  # type: ignore[import-not-found]
from torch.utils.tensorboard import SummaryWriter  # type: ignore[import-not-found]
from transformers import BertTokenizerFast  # type: ignore[import-not-found]
from sentence_transformers import SentenceTransformer, InputExample, losses  # type: ignore[import-not-found]
from sentence_transformers.evaluation import InformationRetrievalEvaluator  # type: ignore[import-not-found]

# [monolith] stripped: from src.encoder import ContrastiveLoss, SentenceEncoder
# [monolith] stripped: from src.utils import Config, get_logger

log = get_logger(__name__)


@dataclass
class TrainConfig:
    batch_size: int = 32
    lr: float = 3e-4
    epochs: int = 5
    weight_decay: float = 1e-2
    temperature: float = 0.07
    warmup_steps: int = 100
    grad_clip: float = 1.0


class AcademicPairDataset(Dataset):
    def __init__(self, pairs_path: Path, tokenizer: BertTokenizerFast, max_len: int) -> None:
        with pairs_path.open("r", encoding="utf-8") as f:
            self.pairs = json.load(f)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.pairs[idx]
        title = item["title"]
        abstract = item["abstract"]

        t_enc = self.tokenizer(
            title,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        a_enc = self.tokenizer(
            abstract,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "title_ids": t_enc["input_ids"].squeeze(0),
            "title_mask": t_enc["attention_mask"].squeeze(0),
            "abstract_ids": a_enc["input_ids"].squeeze(0),
            "abstract_mask": a_enc["attention_mask"].squeeze(0),
        }


def _load_pairs_for_st(pairs_path: Path, lang_filter: str | None = None) -> List[InputExample]:
    with pairs_path.open("r", encoding="utf-8") as f:
        pairs = json.load(f)
    examples: List[InputExample] = []
    for p in pairs:
        if lang_filter and p.get("language") != lang_filter:
            continue
        examples.append(InputExample(texts=[p["title"], p["abstract"]], label=1.0))
    return examples


def _build_ir_evaluator(examples: List[InputExample], name: str) -> InformationRetrievalEvaluator | None:
    if not examples:
        return None

    queries: Dict[str, str] = {}
    corpus: Dict[str, str] = {}
    relevant_docs: Dict[str, set[str]] = {}
    for idx, example in enumerate(examples):
        if len(example.texts) < 2:
            continue
        query_id = f"q-{idx}"
        doc_id = f"d-{idx}"
        queries[query_id] = example.texts[0]
        corpus[doc_id] = example.texts[1]
        relevant_docs[query_id] = {doc_id}

    if not queries or not corpus:
        return None
    return InformationRetrievalEvaluator(queries=queries, corpus=corpus, relevant_docs=relevant_docs, name=name)


def _build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def _build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return 0.5 * (
            1.0
            + torch.cos(torch.tensor((step - warmup_steps) / max(1, total_steps - warmup_steps) * 3.14159)).item()
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model: SentenceEncoder,
    loss_fn: ContrastiveLoss,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    grad_clip: float,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
) -> float:
    model.train()
    total_loss = 0.0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        title_ids = batch["title_ids"].to(device)
        title_mask = batch["title_mask"].to(device)
        abstract_ids = batch["abstract_ids"].to(device)
        abstract_mask = batch["abstract_mask"].to(device)

        with autocast(device_type=device.type, enabled=(device.type == "cuda")):
            z1 = model(title_ids, title_mask)  # type: ignore
            z2 = model(abstract_ids, abstract_mask)  # type: ignore
            loss = loss_fn(z1, z2)  # type: ignore

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += float(loss.item())
    return total_loss / max(1, len(loader))


@torch.no_grad()
def evaluate_epoch(
    model: SentenceEncoder,
    loss_fn: ContrastiveLoss,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    for batch in loader:
        title_ids = batch["title_ids"].to(device)
        title_mask = batch["title_mask"].to(device)
        abstract_ids = batch["abstract_ids"].to(device)
        abstract_mask = batch["abstract_mask"].to(device)
        z1 = model(title_ids, title_mask)  # type: ignore
        z2 = model(abstract_ids, abstract_mask)  # type: ignore
        loss = loss_fn(z1, z2)  # type: ignore
        total_loss += float(loss.item())
    return total_loss / max(1, len(loader))


def train() -> Tuple[Path, float]:
    cfg = Config()
    cfg.ensure_dirs()
    train_cfg = TrainConfig()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")

    model = SentenceEncoder(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        d_ff=cfg.d_ff,
        max_seq_len=cfg.max_seq_len,
        dropout=cfg.dropout,
    ).to(device)

    loss_fn = ContrastiveLoss(temperature=train_cfg.temperature)
    optimizer = _build_optimizer(model, train_cfg)

    train_ds = AcademicPairDataset(cfg.data_dir / "training_pairs_train.json", tokenizer, cfg.max_seq_len)
    val_ds = AcademicPairDataset(cfg.data_dir / "training_pairs_val.json", tokenizer, cfg.max_seq_len)
    train_loader = DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=train_cfg.batch_size, shuffle=False)

    total_steps = train_cfg.epochs * max(1, len(train_loader))
    scheduler = _build_scheduler(optimizer, total_steps, train_cfg.warmup_steps)
    scaler = GradScaler(device=device.type, enabled=(device.type == "cuda"))

    writer = SummaryWriter(log_dir=str(cfg.models_dir / "runs"))
    best_val = float("inf")
    best_path = cfg.checkpoints_dir / "best.pt"

    start = time.time()
    for epoch in range(train_cfg.epochs):
        train_loss = train_one_epoch(
            model,
            loss_fn,
            train_loader,
            optimizer,
            scaler,
            device,
            train_cfg.grad_clip,
            scheduler,
        )
        val_loss = evaluate_epoch(model, loss_fn, val_loader, device)

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)

        ckpt_path = cfg.checkpoints_dir / f"epoch_{epoch:02d}_loss_{val_loss:.4f}.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_loss": val_loss,
            },
            ckpt_path,
        )

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), best_path)

        log.info("Epoch %d: train=%.4f val=%.4f", epoch, train_loss, val_loss)

    elapsed = time.time() - start
    log.info("Training done in %.1fs. Best val=%.4f (%s)", elapsed, best_val, best_path)
    writer.close()
    return best_path, best_val


def _save_embeddings(
    texts: List[str],
    model: SentenceTransformer,
    output_path: Path,
    batch_size: int = 32,
) -> None:
    emb = model.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
    torch.save(torch.tensor(emb), output_path)


def finetune_minilm(data_dir: Path, output_dir: Path, epochs: int = 3) -> Path:
    model_name = "paraphrase-multilingual-MiniLM-L12-v2"
    model = SentenceTransformer(model_name)
    train_examples = _load_pairs_for_st(data_dir / "training_pairs_train.json")
    val_examples = _load_pairs_for_st(data_dir / "training_pairs_val.json")

    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=32)
    train_loss = losses.MultipleNegativesRankingLoss(model)
    evaluator = _build_ir_evaluator(val_examples, name="minilm-val")

    output_dir.mkdir(parents=True, exist_ok=True)
    fit_kwargs = dict(  # type: ignore
        train_objectives=[(train_dataloader, train_loss)],  # type: ignore
        epochs=epochs,  # type: ignore
        output_path=str(output_dir),  # type: ignore
        warmup_steps=100,  # type: ignore
        show_progress_bar=True,  # type: ignore
    )
    if evaluator is not None:
        fit_kwargs["evaluator"] = evaluator
    model.fit(**fit_kwargs)

    texts = [ex.texts[0] for ex in train_examples]
    _save_embeddings(texts, model, data_dir / "embeddings" / "minilm_after.pt")
    return output_dir


def finetune_berturk(data_dir: Path, output_dir: Path, epochs: int = 3, lang: str = "tr") -> Path:
    model_name = "emrecan/bert-base-turkish-cased-mean-nli-stsb-tr"
    model = SentenceTransformer(model_name)
    train_examples = _load_pairs_for_st(data_dir / "training_pairs_train.json", lang_filter=lang)
    val_examples = _load_pairs_for_st(data_dir / "training_pairs_val.json", lang_filter=lang)

    if not train_examples:
        raise ValueError("No Turkish training pairs found. Rebuild training pairs with language labels.")

    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=32)
    train_loss = losses.MultipleNegativesRankingLoss(model)
    evaluator = _build_ir_evaluator(val_examples, name="berturk-val")

    output_dir.mkdir(parents=True, exist_ok=True)
    fit_kwargs = dict(  # type: ignore
        train_objectives=[(train_dataloader, train_loss)],  # type: ignore
        epochs=epochs,  # type: ignore
        output_path=str(output_dir),  # type: ignore
        warmup_steps=100,  # type: ignore
        show_progress_bar=True,  # type: ignore
    )
    if evaluator is not None:
        fit_kwargs["evaluator"] = evaluator
    model.fit(**fit_kwargs)

    texts = [ex.texts[0] for ex in train_examples]
    _save_embeddings(texts, model, data_dir / "embeddings" / "berturk_after.pt")
    return output_dir


if __name__ == "__main__":
    pass
# ----------------------------------------------------------------------------------------
# END src/train.py
# ----------------------------------------------------------------------------------------


# ========================================================================================
# BEGIN scripts/* (moved into monolith CLI)
# ========================================================================================

from datetime import datetime
import random
import shutil
import time


def _read_json_any_encoding(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return json.loads(path.read_text(encoding="utf-8-sig"))


def run_retrieval_eval_cli(gt: str, top_k: int = 5) -> tuple[Path, Path | None]:
    gt_path = Path(gt).resolve()
    questions = _read_json_any_encoding(gt_path)
    if not isinstance(questions, list):
        raise SystemExit("Ground-truth JSON must be a list")

    runs = [
        {"label": "paraphrase-multilingual-MiniLM-L12-v2", "model": "paraphrase-multilingual-MiniLM-L12-v2"},
        {
            "label": "paraphrase-multilingual-MiniLM-L12-v2+hybrid",
            "model": "paraphrase-multilingual-MiniLM-L12-v2",
            "retrieval_mode": "hybrid",
        },
        {"label": "minilm_v2", "model": "minilm_v2"},
        {"label": "minilm_v2+hybrid", "model": "minilm_v2", "retrieval_mode": "hybrid"},
        {
            "label": "paraphrase-multilingual-MiniLM-L12-v2+rerank",
            "model": "paraphrase-multilingual-MiniLM-L12-v2",
            "rerank": True,
            "reranker_model_name": "reranker_synth_v1",
        },
        {"label": "minilm_v2+rerank", "model": "minilm_v2", "rerank": True, "reranker_model_name": "reranker_synth_v1"},
    ]

    rows = []
    summaries = []
    for run in runs:
        name = run["label"]
        model_key = run["model"]
        use_rerank = bool(run.get("rerank", False))
        retrieval_mode = str(run.get("retrieval_mode", "dense"))
        reranker_model_name = str(run.get("reranker_model_name", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"))
        try:
            df = benchmark_retrieval(
                questions,
                str(model_key),
                top_k=max(1, int(top_k)),
                use_rerank=use_rerank,
                search_all_languages=True,
                retrieval_mode=retrieval_mode,
                reranker_model_name=reranker_model_name,
            )
        except Exception as exc:
            print(f"Skipping {name}: {exc}")
            continue

        df["model"] = name
        rows.append(df)
        summaries.append(summarize_retrieval(df, model_name=str(name)))

    if not rows:
        raise RuntimeError("No retrieval results were produced.")

    out = pd.concat(rows, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()

    cfg = Config()
    cfg.ensure_dirs()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    detail_path = cfg.results_dir / f"retrieval_detail_{stamp}.csv"
    summary_path = cfg.results_dir / f"retrieval_summary_{stamp}.csv"
    out.to_csv(detail_path, index=False)
    if not summary.empty:
        summary.to_csv(summary_path, index=False)
        return detail_path, summary_path
    return detail_path, None


def _latest_results_file(prefix: str) -> Path | None:
    cfg = Config()
    cfg.ensure_dirs()
    files = sorted(cfg.results_dir.glob(f"{prefix}_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def _format_df_markdown_table(df: pd.DataFrame) -> str:
    # Keep it dependency-free: use pandas' markdown if available, else fallback.
    try:
        return df.to_markdown(index=False)  # type: ignore[attr-defined]
    except Exception:
        return df.to_string(index=False)


def _correlation_matrix(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    numeric = df[cols].apply(pd.to_numeric, errors="coerce")
    corr = numeric.corr(numeric_only=True).round(3)
    corr.insert(0, "metric", corr.index)
    return corr.reset_index(drop=True)


def _summarize_by_language(detail: pd.DataFrame) -> pd.DataFrame:
    if detail.empty or "question_language" not in detail.columns:
        return pd.DataFrame()
    rows = []
    for lang, part in detail.groupby(detail["question_language"].fillna("unknown")):
        s = summarize_retrieval(part)
        if s.empty:
            continue
        s.insert(0, "language", lang)
        rows.append(s)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def write_metrics_report_md(
    *,
    out_path: Path,
    summary_csv: Path,
    detail_csv: Path,
    best_model_label: str = "paraphrase-multilingual-MiniLM-L12-v2+hybrid",
) -> Path:
    """Create a presentation-ready Markdown report from retrieval eval CSVs."""
    summary = pd.read_csv(summary_csv)
    detail = pd.read_csv(detail_csv)

    # Sort for leaderboard view.
    sort_cols = [c for c in ["mrr", "hit@1", "hit@5", "p@1"] if c in summary.columns]
    summary_sorted = summary.sort_values(by=sort_cols, ascending=False) if sort_cols else summary

    best_row = None
    if "model" in summary_sorted.columns:
        match = summary_sorted[summary_sorted["model"] == best_model_label]
        if not match.empty:
            best_row = match.iloc[0].to_dict()
        elif not summary_sorted.empty:
            best_row = summary_sorted.iloc[0].to_dict()

    # Per-model, per-language breakdown (TR/EN).
    by_lang_sections: List[str] = []
    if "model" in detail.columns:
        for model_label, part in detail.groupby("model"):
            lang_df = _summarize_by_language(part)
            if lang_df.empty:
                continue
            by_lang_sections.append(f"### {model_label}\n\n{_format_df_markdown_table(lang_df)}\n")

    # Correlation matrix: compute on the best model only to avoid mixing different distributions.
    corr_block = ""
    if "model" in detail.columns and best_row and "model" in best_row:
        best_label = str(best_row["model"])
        best_detail = detail[detail["model"] == best_label].copy()
        corr_cols = [c for c in ["p@1", "p@3", "p@5", "ap@5", "recall@1", "recall@3", "recall@5", "hit@1", "hit@3", "hit@5", "ndcg@5", "reciprocal_rank"] if c in best_detail.columns]
        if corr_cols:
            corr = _correlation_matrix(best_detail, corr_cols)
            corr_block = f"## Korelasyon Matrisi (best model: `{best_label}`)\n\n{_format_df_markdown_table(corr)}\n"

    # Standards / risk notes are static guidance; kept concise for slides.
    best_line = ""
    if best_row:
        best_line = (
            f"- En iyi kombinasyon: `{best_row.get('model','')}` | "
            f"`mrr={best_row.get('mrr')}` `hit@5={best_row.get('hit@5')}` `p@1={best_row.get('p@1')}` "
            f"`ndcg@5={best_row.get('ndcg@5')}` `map@5={best_row.get('map@5')}`\n"
        )

    text = (
        "# AcademIQ Retrieval Metrik Raporu\n\n"
        f"Kaynak CSV:\n- summary: `{summary_csv}`\n- detail: `{detail_csv}`\n\n"
        "## Leaderboard (tüm modeller)\n\n"
        f"{_format_df_markdown_table(summary_sorted)}\n\n"
        "## En iyi kombinasyon\n\n"
        f"{best_line}\n"
        "## Metrikler ne işe yarıyor?\n\n"
        "- `p@k`: ilk k sonuçta doğruluk oranı (ilk sıraların kalitesi)\n"
        "- `recall@k`: doğru sonuçları yakalama oranı (k büyüdükçe kapsama)\n"
        "- `hit@k`: ilk k içinde en az 1 doğru var mı (RAG için pratik)\n"
        "- `mrr`: ilk doğru sonucun ortalama ters sırası (ne kadar erken doğru geliyor)\n"
        "- `ndcg@5`: sıralama kalitesi (erken doğruyu daha çok ödüller, normalize)\n"
        "- `map@5`: AP@5 ortalaması; birden çok doğru varsa erken doğruyu ödüller\n\n"
        "## Standart (öneri)\n\n"
        "- Retrieval release gate: `hit@5 >= 0.85` ve `mrr >= 0.75` (TR/EN ayrı rapor)\n"
        "- Üretimde ek izlemler: `p95 latency`, hata oranı, maliyet, abstain/no-answer oranı\n\n"
        "## Overfit / Halüsinasyon riski (kısa)\n\n"
        "- Bu metrikler retrieval kalitesini ölçer; **cevabın context’e sadakatini** ölçmez.\n"
        "- Overfit riski: GT aynı retrieval ayarlarıyla üretildiyse metrik şişebilir; dev/test ayrımı ve insan doğrulaması şart.\n\n"
        "## TR/EN kırılımı (model bazında)\n\n"
        + ("\n".join(by_lang_sections) if by_lang_sections else "_Dil kırılımı üretilemedi (detail CSV'de `question_language` yok)._ \n")
        + "\n"
        + corr_block
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Write with BOM so Windows tools display Turkish characters correctly.
    out_path.write_text(text, encoding="utf-8-sig")
    return out_path


def _first_nonempty(*values: object) -> str:
    for v in values:
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _fix_mojibake(s: str) -> str:
    if not s:
        return s
    suspicious = any(x in s for x in ["Ãƒ", "Ã…", "Ã¢â‚¬", "Ã‚", "Ã„", "Ã–", "Ãœ"])
    if not suspicious:
        return s
    try:
        repaired = s.encode("latin-1", errors="strict").decode("utf-8", errors="strict")
    except Exception:
        return s
    bad = sum(s.count(x) for x in ["Ãƒ", "Ã…", "Ã¢â‚¬", "Ã‚"])
    good = sum(repaired.count(x) for x in ["Ãƒ", "Ã…", "Ã¢â‚¬", "Ã‚"])
    return repaired if good < bad else s


def _make_manual_eval_question(lang: str, title: str, abstract: str, snippet: str) -> str:
    if lang == "tr":
        if title:
            return f"“{title}” makalesinin temel amaci nedir?"
        if abstract:
            return "Bu calismada temel hedef/katki nedir?"
        return f"Asagidaki metne gore calismanin ana konusu nedir?\n\n{snippet}"
    if title:
        return f"What is the main contribution of the paper “{title}”?"
    if abstract:
        return "What is the main goal/contribution described in this work?"
    return f"Based on the following excerpt, what is the main topic?\n\n{snippet}"


def _load_pdf_examples(chunks_dir: Path, lang: str, limit: int) -> List[Dict[str, object]]:
    pdfs: Dict[str, Dict[str, object]] = {}
    for chunk_file in sorted(chunks_dir.glob("*_chunks.json")):
        try:
            chunks = json.loads(chunk_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not chunks:
            continue
        first = chunks[0]
        src = str(first.get("source", "")) or str(chunk_file)
        if src in pdfs:
            continue
        title = _fix_mojibake(_first_nonempty(first.get("title"), ""))
        abstract = _fix_mojibake(_first_nonempty(first.get("abstract"), ""))
        text0 = _fix_mojibake(_first_nonempty(first.get("text"), ""))
        snippet = (text0[:300] + "...") if len(text0) > 300 else text0  # type: ignore
        pdfs[src] = {"language": lang, "source": src, "title": title, "abstract": abstract, "snippet": snippet}
        if len(pdfs) >= limit:
            break
    return list(pdfs.values())


def build_manual_eval_candidates_cli(out: str, seed: int = 42, n_tr: int = 100, n_en: int = 100) -> Path:
    cfg = Config()
    cfg.ensure_dirs()

    rng = random.Random(int(seed))
    tr_pool = _load_pdf_examples(cfg.chunks_tr_dir, "tr", limit=max(300, int(n_tr) * 2))
    en_pool = _load_pdf_examples(cfg.chunks_en_dir, "en", limit=max(300, int(n_en) * 2))
    rng.shuffle(tr_pool)
    rng.shuffle(en_pool)

    tr_take = tr_pool[: max(0, int(n_tr))]  # type: ignore
    en_take = en_pool[: max(0, int(n_en))]  # type: ignore

    rows: List[Dict[str, object]] = []
    for item in tr_take + en_take:
        lang = str(item.get("language", "unknown"))
        title = str(item.get("title", ""))
        abstract = str(item.get("abstract", ""))
        snippet = str(item.get("snippet", ""))
        question = _make_manual_eval_question(lang, title, abstract, snippet)
        rows.append({"question": question, "language": lang, "hint": {"source": item.get("source", ""), "title": title}})

    out_path = Path(out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    return out_path


def _pick_best_hit(hits: List[Dict[str, object]], *, hint_source: str = "") -> Dict[str, object] | None:
    if not hits:
        return None
    if hint_source:
        for h in hits:
            if str(h.get("source", "")) == hint_source:
                return h
    aim_markers = [
        "bu çalışmanın amacı",
        "çalışmanın amacı",
        "bu araştırmanın amacı",
        "this study aims",
        "the aim of this study",
        "the purpose of this study",
        "objective",
        "purpose",
        "aim",
    ]
    for h in hits:
        t = str(h.get("text", "")).casefold()
        if any(m in t for m in aim_markers):
            return h
    return hits[0]


def auto_annotate_manual_eval_cli(
    candidates: str,
    out: str,
    model: str = "paraphrase-multilingual-MiniLM-L12-v2",
    retrieval_mode: str = "hybrid",
    top_k: int = 10,
    limit: int = 0,
) -> Path:
    cand_path = Path(candidates).resolve()
    out_path = Path(out).resolve()
    items = _read_json_any_encoding(cand_path)
    if not isinstance(items, list):
        raise SystemExit("candidates must be a JSON list")
    if int(limit) > 0:
        items = items[: int(limit)]  # type: ignore

    emb = load_embedding_model(model)
    rows: List[Dict[str, object]] = []
    for i, c in enumerate(items, start=1):
        if not isinstance(c, dict):
            continue
        q = str(c.get("question", "")).strip()
        if not q:
            continue
        lang = str(c.get("language", "auto"))
        if lang in {"auto", "unknown"}:
            lang = detect_language(q)
        hint = c.get("hint") if isinstance(c.get("hint"), dict) else {}
        hint_source = str(hint.get("source", "")) if isinstance(hint, dict) else ""

        hits = search_across_indexes(
            q,
            emb,
            model,
            top_k=max(1, int(top_k)),
            lang=lang if lang in {"en", "tr"} else None,
            search_all_languages=(lang not in {"en", "tr"}),
            retrieval_mode=str(retrieval_mode),
        )
        best = _pick_best_hit(hits, hint_source=hint_source)
        if best is None:
            continue
        rows.append(
            {
                "question": q,
                "language": lang,
                "relevant_chunk_ids": [str(best.get("chunk_id", ""))],
                "relevant_sources": [
                    {"source": str(best.get("source", "")), "page": int(best.get("page", 0) or 0)}  # type: ignore
                    if isinstance(best.get("page"), int)
                    else {"source": str(best.get("source", "")), "page": None}
                ],
                "reference_answer": "",
                "auto": True,
            }
        )
        if i % 25 == 0:
            print("processed", i)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    return out_path


def scale_to_10k_cli(
    target_total: int = 10_000,
    target_en: int = 5_000,
    target_tr: int = 5_000,
    max_minutes: int = 0,
    openalex_max_new: int = 50,
    openalex_sleep: int = 2,
    openalex_state: str = "data/download_state_openalex.json",
    dergipark_max_new: int = 50,
    dergipark_sleep: int = 4,
    dergipark_pages: int = 30,
    arxiv_batch_size: int = 12,
    arxiv_sleep: int = 15,
) -> None:
    cfg = Config()
    cfg.ensure_dirs()
    log = get_logger(__name__)

    lock_path = cfg.data_dir / "download_10k.lock"
    acquired = False
    for _attempt in range(2):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, str(os.getpid()).encode("utf-8"))
            finally:
                os.close(fd)
            acquired = True
            break
        except FileExistsError:
            try:
                pid = int(lock_path.read_text(encoding="utf-8").strip() or "0")
            except Exception:
                pid = 0
            if pid > 0:
                try:
                    os.kill(pid, 0)  # type: ignore[arg-type]
                    log.warning("Another scale_to_10k is running (pid=%s). Exiting.", pid)
                    return
                except OSError:
                    try:
                        lock_path.unlink()
                    except OSError:
                        pass
                    continue
            try:
                lock_path.unlink()
            except OSError:
                pass
            continue

    if not acquired:
        log.warning("Could not acquire download_10k.lock. Exiting.")
        return

    def _count_pdfs(dirpath: Path) -> int:
        return len(list(dirpath.glob("*.pdf")))

    try:
        if target_en + target_tr != target_total:
            log.warning(
                "target_total=%d but target_en+target_tr=%d; continuing with explicit EN/TR targets.",
                target_total,
                target_en + target_tr,
            )

        deadline = None
        if max_minutes and max_minutes > 0:
            deadline = time.time() + (max_minutes * 60)

        openalex_state_path = (ROOT / openalex_state).resolve()
        q_idx = 0

        while True:
            if deadline is not None and time.time() >= float(deadline):  # type: ignore
                log.info("Reached max runtime; stopping.")
                break

            en_count = _count_pdfs(cfg.raw_en_dir)
            tr_count = _count_pdfs(cfg.raw_tr_dir)
            total = en_count + tr_count
            log.info(
                "Counts: total=%d en=%d tr=%d (targets: en=%d tr=%d)",
                total,
                en_count,
                tr_count,
                target_en,
                target_tr,
            )

            if en_count >= target_en and tr_count >= target_tr:
                log.info("Targets reached.")
                break

            if tr_count < target_tr:
                try:
                    n_oa = download_openalex_pdfs(
                        target=target_tr,
                        sleep_seconds=openalex_sleep,
                        max_new=max(1, int(openalex_max_new)),
                        state_path=openalex_state_path,
                    )
                    log.info("OpenAlex downloaded %d new TR PDFs this round.", n_oa)
                except Exception as exc:
                    log.warning("OpenAlex round failed: %s", exc)

                try:
                    n_dp = download_dergipark_pdfs(
                        target=target_tr,
                        sleep_seconds=dergipark_sleep,
                        pages=dergipark_pages,
                        max_new=max(1, int(dergipark_max_new)),
                    )
                    log.info("DergiPark downloaded %d new TR PDFs this round.", n_dp)
                except Exception as exc:
                    log.warning("DergiPark round failed: %s", exc)

            if en_count < target_en:
                query = DEFAULT_QUERIES[q_idx % len(DEFAULT_QUERIES)]  # type: ignore
                q_idx += 1  # type: ignore
                try:
                    fetch_arxiv_papers(query=query, max_results=arxiv_batch_size, lang="en")
                except Exception as exc:
                    log.warning("arXiv batch failed: %s", exc)
                time.sleep(arxiv_sleep)
    finally:
        try:
            if lock_path.exists():
                lock_path.unlink()
        except OSError:
            pass


def chunk_tune_one_cli(
    model: str,
    gt: str,
    chunk_size: int,
    overlap: int,
    top_k: int,
    retrieval_mode: str,
    chunks_out: str,
    vectorstore_dir: str,
    summary_out: str,
    clean: bool = False,
    max_pdfs: int = 0,
) -> Path:
    chunks_out_path = Path(chunks_out).resolve()
    vectorstore_dir_path = Path(vectorstore_dir).resolve()
    summary_out_path = Path(summary_out).resolve()
    gt_path = Path(gt).resolve()

    os.environ["VECTORSTORE_DIR"] = str(vectorstore_dir_path)

    cfg = Config()
    cfg.ensure_dirs()

    if clean:
        if chunks_out_path.exists():
            shutil.rmtree(chunks_out_path, ignore_errors=True)
        if vectorstore_dir_path.exists():
            shutil.rmtree(vectorstore_dir_path, ignore_errors=True)

    chunks_out_path.mkdir(parents=True, exist_ok=True)
    vectorstore_dir_path.mkdir(parents=True, exist_ok=True)
    summary_out_path.parent.mkdir(parents=True, exist_ok=True)

    log = get_logger(__name__)
    log.info("Chunking: size=%d overlap=%d -> %s", int(chunk_size), int(overlap), chunks_out_path)
    run_pipeline(
        cfg.raw_dir,
        chunks_out_path,
        split_output_by_lang=True,
        include_unknown=False,
        chunk_size=int(chunk_size),
        chunk_overlap=int(overlap),
        max_pdfs=int(max_pdfs) if int(max_pdfs) > 0 else None,
    )

    emb = load_embedding_model(model)

    tr_dir = chunks_out_path / "tr"
    en_dir = chunks_out_path / "en"
    tr_chunks = load_chunks(tr_dir) if tr_dir.exists() else []
    en_chunks = load_chunks(en_dir) if en_dir.exists() else []
    log.info("Loaded chunks: tr=%d en=%d", len(tr_chunks), len(en_chunks))

    if tr_chunks:
        build_index(tr_chunks, emb, f"{model}_tr")
    if en_chunks:
        build_index(en_chunks, emb, f"{model}_en")

    questions = _read_json_any_encoding(gt_path)
    if not isinstance(questions, list):
        raise SystemExit("gt must be a JSON list")

    df = benchmark_retrieval(
        questions,
        model,
        top_k=max(1, int(top_k)),
        use_rerank=False,
        search_all_languages=True,
        retrieval_mode=str(retrieval_mode),
    )
    summary_df = summarize_retrieval(df, model_name=f"{model}+{retrieval_mode}")
    summary = summary_df.iloc[0].to_dict() if not summary_df.empty else {}

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "gt": str(gt_path),
        "model": model,
        "retrieval_mode": retrieval_mode,
        "chunk_size": int(chunk_size),
        "chunk_overlap": int(overlap),
        "vectorstore_dir": str(vectorstore_dir_path),
        "chunks_out": str(chunks_out_path),
        "metrics": summary,
    }
    summary_out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_out_path


def chunk_tuning_grid_cli(
    model: str,
    gt: str,
    retrieval_mode: str,
    top_k: int,
    clean: bool,
    max_pdfs: int,
    chunk_sizes: str,
    overlaps: str,
) -> Path:
    sizes = [int(x.strip()) for x in str(chunk_sizes).split(",") if x.strip()]
    ovs = [int(x.strip()) for x in str(overlaps).split(",") if x.strip()]
    if not sizes or not ovs:
        raise SystemExit("Provide non-empty --chunk-sizes and --overlaps")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tuning_root = ROOT / "data" / "chunk_tuning" / stamp
    tuning_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for cs in sizes:
        for ov in ovs:
            run_dir = tuning_root / f"cs{cs}_ov{ov}"
            chunks_out = run_dir / "chunks"
            vectorstore_dir = run_dir / "vectorstore"
            summary_out = run_dir / "summary.json"

            summary_path = chunk_tune_one_cli(
                model=model,
                gt=str(Path(gt).resolve()),
                chunk_size=int(cs),
                overlap=int(ov),
                top_k=int(top_k),
                retrieval_mode=str(retrieval_mode),
                chunks_out=str(chunks_out),
                vectorstore_dir=str(vectorstore_dir),
                summary_out=str(summary_out),
                clean=bool(clean),
                max_pdfs=int(max_pdfs),
            )

            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            metrics = payload.get("metrics") or {}
            rows.append(
                {
                    "chunk_size": cs,
                    "chunk_overlap": ov,
                    "hit@1": metrics.get("hit@1"),
                    "hit@3": metrics.get("hit@3"),
                    "hit@5": metrics.get("hit@5"),
                    "mrr": metrics.get("mrr"),
                    "p@1": metrics.get("p@1"),
                    "p@3": metrics.get("p@3"),
                    "p@5": metrics.get("p@5"),
                    "questions": metrics.get("questions"),
                    "summary_path": str(summary_path),
                }
            )

    df = pd.DataFrame(rows)
    out_path = ROOT / "evaluation" / "results" / f"chunk_tuning_grid_{stamp}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values(by=["mrr", "hit@1"], ascending=False).to_csv(out_path, index=False)
    return out_path


def cli_main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="academiq_single.py")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run-retrieval-eval")
    p.add_argument("--gt", default=str(ROOT / "evaluation" / "ground_truth.json"))
    p.add_argument("--top-k", type=int, default=5)

    p = sub.add_parser("write-metrics-report")
    p.add_argument("--summary-csv", default="", help="Default: latest retrieval_summary_*.csv")
    p.add_argument("--detail-csv", default="", help="Default: latest retrieval_detail_*.csv")
    p.add_argument("--out", default="", help="Default: evaluation/results/metrics_report_<timestamp>.md")
    p.add_argument("--best-model-label", default="paraphrase-multilingual-MiniLM-L12-v2+hybrid")

    p = sub.add_parser("build-manual-eval-candidates")
    p.add_argument("--out", default=str(ROOT / "evaluation" / "manual_eval_candidates.json"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-tr", type=int, default=100)
    p.add_argument("--n-en", type=int, default=100)

    p = sub.add_parser("auto-annotate-manual-eval")
    p.add_argument("--candidates", default=str(ROOT / "evaluation" / "manual_eval_candidates.json"))
    p.add_argument("--out", default=str(ROOT / "evaluation" / "manual_ground_truth.json"))
    p.add_argument("--model", default="paraphrase-multilingual-MiniLM-L12-v2")
    p.add_argument("--retrieval-mode", choices=["dense", "hybrid", "lexical"], default="hybrid")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--limit", type=int, default=0)

    p = sub.add_parser("scale-to-10k")
    p.add_argument("--target-total", type=int, default=10_000)
    p.add_argument("--target-en", type=int, default=5_000)
    p.add_argument("--target-tr", type=int, default=5_000)
    p.add_argument("--max-minutes", type=int, default=0)
    p.add_argument("--openalex-max-new", type=int, default=50)
    p.add_argument("--openalex-sleep", type=int, default=2)
    p.add_argument("--openalex-state", default="data/download_state_openalex.json")
    p.add_argument("--dergipark-max-new", type=int, default=50)
    p.add_argument("--dergipark-sleep", type=int, default=4)
    p.add_argument("--dergipark-pages", type=int, default=30)
    p.add_argument("--arxiv-batch-size", type=int, default=12)
    p.add_argument("--arxiv-sleep", type=int, default=15)

    p = sub.add_parser("chunk-tune-one")
    p.add_argument("--model", default="paraphrase-multilingual-MiniLM-L12-v2")
    p.add_argument("--gt", default=str(ROOT / "evaluation" / "ground_truth.json"))
    p.add_argument("--chunk-size", type=int, required=True)
    p.add_argument("--overlap", type=int, required=True)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--retrieval-mode", choices=["dense", "hybrid", "lexical"], default="hybrid")
    p.add_argument("--chunks-out", required=True)
    p.add_argument("--vectorstore-dir", required=True)
    p.add_argument("--summary-out", required=True)
    p.add_argument("--clean", action="store_true")
    p.add_argument("--max-pdfs", type=int, default=0)

    p = sub.add_parser("chunk-tuning-grid")
    p.add_argument("--model", default="paraphrase-multilingual-MiniLM-L12-v2")
    p.add_argument("--gt", default=str(ROOT / "evaluation" / "ground_truth.json"))
    p.add_argument("--retrieval-mode", choices=["dense", "hybrid", "lexical"], default="hybrid")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--clean", action="store_true")
    p.add_argument("--max-pdfs", type=int, default=0)
    p.add_argument("--chunk-sizes", default="512,768,1024")
    p.add_argument("--overlaps", default="64,128")

    args = parser.parse_args(argv)

    if args.cmd == "run-retrieval-eval":
        detail, summary = run_retrieval_eval_cli(gt=args.gt, top_k=args.top_k)
        print("Wrote", detail)
        if summary is not None:
            print("Wrote", summary)
        return
    if args.cmd == "write-metrics-report":
        summary_csv = Path(args.summary_csv).resolve() if str(args.summary_csv).strip() else _latest_results_file("retrieval_summary")
        detail_csv = Path(args.detail_csv).resolve() if str(args.detail_csv).strip() else _latest_results_file("retrieval_detail")
        if summary_csv is None or detail_csv is None:
            raise SystemExit("Could not find retrieval_summary_*.csv or retrieval_detail_*.csv in evaluation/results.")
        out = Path(args.out).resolve() if str(args.out).strip() else (Config().results_dir / f"metrics_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")
        out_path = write_metrics_report_md(
            out_path=out,
            summary_csv=Path(summary_csv),  # type: ignore
            detail_csv=Path(detail_csv),  # type: ignore
            best_model_label=str(args.best_model_label),
        )
        print("WROTE", out_path)
        return
    if args.cmd == "build-manual-eval-candidates":
        out_path = build_manual_eval_candidates_cli(args.out, seed=args.seed, n_tr=args.n_tr, n_en=args.n_en)
        print("WROTE", out_path, "count=", len(list(_read_json_any_encoding(out_path))))  # type: ignore
        return
    if args.cmd == "auto-annotate-manual-eval":
        out_path = auto_annotate_manual_eval_cli(
            args.candidates,
            args.out,
            model=args.model,
            retrieval_mode=args.retrieval_mode,
            top_k=args.top_k,
            limit=args.limit,
        )
        print("WROTE", out_path)
        return
    if args.cmd == "scale-to-10k":
        scale_to_10k_cli(
            target_total=args.target_total,
            target_en=args.target_en,
            target_tr=args.target_tr,
            max_minutes=args.max_minutes,
            openalex_max_new=args.openalex_max_new,
            openalex_sleep=args.openalex_sleep,
            openalex_state=args.openalex_state,
            dergipark_max_new=args.dergipark_max_new,
            dergipark_sleep=args.dergipark_sleep,
            dergipark_pages=args.dergipark_pages,
            arxiv_batch_size=args.arxiv_batch_size,
            arxiv_sleep=args.arxiv_sleep,
        )
        return
    if args.cmd == "chunk-tune-one":
        out_path = chunk_tune_one_cli(
            model=args.model,
            gt=args.gt,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            top_k=args.top_k,
            retrieval_mode=args.retrieval_mode,
            chunks_out=args.chunks_out,
            vectorstore_dir=args.vectorstore_dir,
            summary_out=args.summary_out,
            clean=args.clean,
            max_pdfs=args.max_pdfs,
        )
        print("WROTE", out_path)
        return
    if args.cmd == "chunk-tuning-grid":
        out_path = chunk_tuning_grid_cli(
            model=args.model,
            gt=args.gt,
            retrieval_mode=args.retrieval_mode,
            top_k=args.top_k,
            clean=args.clean,
            max_pdfs=args.max_pdfs,
            chunk_sizes=args.chunk_sizes,
            overlaps=args.overlaps,
        )
        print("WROTE", out_path)
        return
    raise SystemExit(f"Unknown cmd: {args.cmd}")


if __name__ == "__main__":
    cli_main()

from __future__ import annotations

"""Streamlit demo app for AcademIQ."""

import logging
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, cast
from json import JSONDecodeError
import warnings

import streamlit as st  # type: ignore[import-not-found]

# Reduce noisy third-party warnings/logs in the terminal (doesn't affect behavior).
warnings.filterwarnings("ignore", message=r"Accessing `__path__` from .*", category=UserWarning)
warnings.filterwarnings(
    "ignore",
    message=r"Core Pydantic V1 functionality isn't compatible with Python 3\.14 or greater\.",
    category=UserWarning,
)
logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
try:  # pragma: no cover - optional dependency behavior
    from transformers.utils import logging as _hf_logging  # type: ignore[import-not-found]

    _hf_logging.set_verbosity_error()
    _hf_logging.disable_progress_bar()
except Exception:
    pass

from academiq_single import answer, summarize  # type: ignore[import-not-found]
from academiq_single import detect_language, parse_pdf  # type: ignore[import-not-found]
from academiq_single import load_embedding_model, search_across_indexes  # type: ignore[import-not-found]
from academiq_single import Config  # type: ignore[import-not-found]

LLMBackend = Literal["ollama", "groq"]

st.set_page_config(page_title="AcademIQ", layout="wide")
st.title("AcademIQ - RAG QA & Summarizer")


def _read_json(path: Path) -> list[dict[str, Any]]:
    """Read JSON from disk, tolerating UTF-8 BOM and empty files."""
    if not path.exists():
        return []
    try:
        text = path.read_text(encoding="utf-8")
        return cast(list[dict[str, Any]], json.loads(text))
    except JSONDecodeError:
        # Common on Windows when the file is UTF-8 with BOM.
        text = path.read_text(encoding="utf-8-sig")
        return cast(list[dict[str, Any]], json.loads(text))
    except Exception:
        # Last resort: treat as empty.
        return []


def _pick_default_relevant_options(
    hits: list[dict[str, Any]],
    *,
    hint_source: str = "",
) -> List[str]:
    """Heuristic preselection to minimize manual effort."""
    if not hits:
        return []

    def _opt(h: dict[str, Any]) -> str:
        return f"{h.get('chunk_id','')} | {Path(str(h.get('source',''))).name} | p{h.get('page','?')}"

    # Prefer hits from the hinted PDF (from candidate queue), if present.
    if hint_source:
        for h in hits:
            if str(h.get("source", "")) == hint_source:
                return [_opt(h)]

    # Prefer "objective/aim" sentences (works well for "amacı nedir" style questions).
    aim_markers = [
        "bu çalışmanın amacı",
        "çalışmanın amacı",
        "bu araştırmanın amacı",
        "this study aims",
        "the aim of this study",
        "the purpose of this study",
        "in this study we",
        "objective",
        "purpose",
        "aim",
    ]
    for h in hits:
        t = str(h.get("text", "")).casefold()
        if any(m in t for m in aim_markers):
            return [_opt(h)]

    # Otherwise, take top-1.
    return [_opt(hits[0])]


with st.sidebar:
    st.header("Ayarlar")
    model_name = st.text_input("Embedding/Index modeli", "paraphrase-multilingual-MiniLM-L12-v2")
    ui_lang = st.selectbox("Yanit dili", ["en", "tr"], index=0)
    retrieval_mode = st.selectbox("Retrieval modu", ["dense", "hybrid", "lexical"], index=1)
    backend = cast(LLMBackend, st.selectbox("LLM Backend", ["ollama", "groq"], index=0))
    top_k = st.slider("Top-K", 1, 10, 5)
    retrieval_lang = st.selectbox("Retrieval dili", ["auto", "en", "tr", "all"], index=0)
    rerank = st.checkbox("Rerank", value=False)
    reranker_model = st.text_input("Reranker modeli", "reranker_synth_v1")

tab_qa, tab_sum, tab_eval = st.tabs(["Soru-Cevap", "Ozetleme", "Degerlendirme"])

with tab_qa:
    st.subheader("PDF yukle ve soru sor")
    uploaded = st.file_uploader("PDF yukle", type=["pdf"])
    question = st.text_input("Soru")

    if st.button("Cevapla"):
        if not question:
            st.warning("Lutfen bir soru gir.")
        else:
            q_lang = detect_language(question) if retrieval_lang == "auto" else retrieval_lang
            index_lang: Optional[str] = None
            search_all_languages = True
            if retrieval_lang in {"en", "tr"}:
                index_lang = retrieval_lang
                search_all_languages = False
            elif retrieval_lang == "auto" and q_lang in {"en", "tr"}:
                index_lang = q_lang
                # For lexical/hybrid, cross-language search is usually harmful.
                if retrieval_mode in {"hybrid", "lexical"}:
                    search_all_languages = False
            result = answer(
                question,
                model_name=model_name,
                backend=backend,
                rerank=rerank,
                top_k=top_k,
                lang=ui_lang,
                index_lang=index_lang,
                search_all_languages=search_all_languages,
                retrieval_mode=retrieval_mode,
                reranker_model_name=reranker_model,
            )
            result_dict = cast(dict[str, Any], result)
            sources = cast(list[dict[str, Any]], result_dict.get("sources", []))
            st.markdown("**Cevap**")
            st.write(str(result_dict.get("answer", "")))
            st.markdown("**Kaynaklar**")
            for i, s in enumerate(sources, start=1):
                score_bits: list[str] = []
                if s.get("rrf_score") is not None:
                    score_bits.append(f"rrf={s['rrf_score']:.4f}")
                if s.get("dense_score") is not None:
                    score_bits.append(f"dense={s['dense_score']:.4f}")
                if s.get("bm25_score") is not None:
                    score_bits.append(f"lexical={s['bm25_score']:.4f}")
                suffix = f" ({', '.join(score_bits)})" if score_bits else ""
                st.write(f"{i}. {s.get('chunk_id', '')}{suffix} - {s.get('text', '')[:300]}")

with tab_sum:
    st.subheader("PDF ozetle")
    uploaded_sum = st.file_uploader("PDF yukle (ozet)", type=["pdf"], key="sum")
    if st.button("Ozetle"):
        if not uploaded_sum:
            st.warning("Lutfen PDF yukle.")
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_sum.read())
                tmp_path = Path(tmp.name)
            pages = parse_pdf(tmp_path)
            text = " ".join(t for _, t in pages)
            summary = summarize(text, backend=backend, lang=ui_lang)
            st.markdown("**Ozet**")
            st.write(summary)

with tab_eval:
    st.subheader("Degerlendirme")
    cfg = Config()
    cfg.ensure_dirs()

    st.markdown("### Manual Eval Builder")
    st.caption("Elle 100-200 soru anotasyonu icin: soru yaz, retrieval calistir, ilgili chunk(lar)i sec ve kaydet.")

    manual_path = cfg.evaluation_dir / "manual_ground_truth.json"
    candidates_path = cfg.evaluation_dir / "manual_eval_candidates.json"
    if "manual_rows" not in st.session_state:
        if manual_path.exists():
            st.session_state.manual_rows = _read_json(manual_path) or []
        else:
            st.session_state.manual_rows = []

    if "manual_candidates" not in st.session_state:
        if candidates_path.exists():
            st.session_state.manual_candidates = _read_json(candidates_path) or []
        else:
            st.session_state.manual_candidates = []

    if "manual_candidate_idx" not in st.session_state:
        st.session_state.manual_candidate_idx = 0

    with st.expander("Candidate Queue (opsiyonel)", expanded=False):
        st.caption(
            "Aday soru kuyruğunu `python academiq_single.py build-manual-eval-candidates` ile üretip buradan hızlı anotasyon yapabilirsin."
        )
        manual_candidates = cast(list[dict[str, Any]], st.session_state.manual_candidates)
        st.write(f"Candidates dosyasi: `{candidates_path}` (toplam {len(manual_candidates)} aday)")
        idx = int(st.session_state.manual_candidate_idx)
        if manual_candidates and idx < len(manual_candidates):
            cur = manual_candidates[idx]
            st.markdown("**Siradaki aday**")
            st.write(cur.get("question", ""))
            hint = cur.get("hint")
            if isinstance(hint, dict) and "title" in hint:
                st.caption(f"Hint title: {hint['title']}")
            st.session_state.manual_current_hint_source = cast(str, cast(dict[str, Any], hint).get("source", "")) if isinstance(hint, dict) else ""
        cols = st.columns(3)
        with cols[0]:
            if st.button("Use Next Candidate", key="use_candidate"):
                idx = int(st.session_state.manual_candidate_idx)
                manual_candidates = cast(list[dict[str, Any]], st.session_state.manual_candidates)
                if manual_candidates and idx < len(manual_candidates):
                    cur = manual_candidates[idx]
                    st.session_state.eval_question = str(cur.get("question", ""))
                    hint = cur.get("hint")
                    st.session_state.manual_current_hint_source = str(cast(dict[str, Any], hint).get("source", "")) if isinstance(hint, dict) else ""
                    st.session_state.manual_candidate_idx = idx + 1
                    st.session_state.eval_hits = []
        with cols[1]:
            if st.button("Skip Candidate", key="skip_candidate"):
                st.session_state.manual_candidate_idx = int(st.session_state.manual_candidate_idx) + 1
        with cols[2]:
            if st.button("Reset Queue", key="reset_candidate"):
                st.session_state.manual_candidate_idx = 0

    col1, col2 = st.columns(2)
    with col1:
        eval_question = st.text_input("Eval sorusu", key="eval_question")
    with col2:
        eval_lang = st.selectbox("Soru dili", ["auto", "en", "tr"], index=0)

    if st.button("Retrieval Calistir", key="eval_retrieve"):
        if not eval_question:
            st.warning("Lutfen soru gir.")
        else:
            q_lang = detect_language(eval_question) if eval_lang == "auto" else eval_lang
            model = load_embedding_model(model_name)
            hits = search_across_indexes(
                eval_question,
                model,
                model_name,
                top_k=max(10, top_k),
                lang=q_lang if q_lang in {"en", "tr"} else None,
                search_all_languages=(q_lang not in {"en", "tr"}),
                retrieval_mode=retrieval_mode,
            )
            st.session_state.eval_hits = hits
            st.session_state.eval_detected_lang = q_lang

    hits = cast(list[dict[str, Any]], st.session_state.get("eval_hits", []))
    if hits:
        st.markdown("**Aday chunklar**")
        options = [f"{h.get('chunk_id','')} | {Path(str(h.get('source',''))).name} | p{h.get('page','?')}" for h in hits]
        opt_to_hit: dict[str, dict[str, Any]] = {opt: h for opt, h in zip(options, hits)}
        hint_source = str(st.session_state.get("manual_current_hint_source", ""))
        default_selected = _pick_default_relevant_options(hits, hint_source=hint_source)
        selected = st.multiselect("Ilgili chunk(lar)i sec", options=options, default=default_selected)

        save_cols = st.columns(3)
        save_clicked = save_cols[0].button("Kaydet", key="eval_save")
        save_next_clicked = save_cols[1].button("Kaydet + Sonraki", key="eval_save_next")
        undo_clicked = save_cols[2].button("Son Kaydi Sil", key="eval_undo")

        if undo_clicked:
            manual_rows = cast(list[dict[str, Any]], st.session_state.manual_rows)
            if manual_rows:
                manual_rows.pop()
                manual_path.write_text(
                    json.dumps(manual_rows, ensure_ascii=False, indent=2),
                    encoding="utf-8-sig",
                )
                st.success(f"Silindi. Toplam: {len(manual_rows)}")
            else:
                st.info("Silinecek kayit yok.")

        if save_clicked or save_next_clicked:
            relevant_ids = [opt.split("|", 1)[0].strip() for opt in selected if opt.strip()]
            if not relevant_ids:
                st.warning("En az 1 chunk sec.")
            else:
                relevant_sources: list[dict[str, Any]] = []
                for opt in selected:
                    h_hit = opt_to_hit.get(opt)
                    if not h_hit:
                        continue
                    src = h_hit.get("source", "")
                    page = h_hit.get("page")
                    if src is not None and isinstance(page, int):
                        relevant_sources.append({"source": str(src), "page": page})
                row: dict[str, Any] = {
                    "question": eval_question,
                    "language": st.session_state.get("eval_detected_lang", "unknown"),
                    "relevant_chunk_ids": relevant_ids,
                    "relevant_sources": relevant_sources,
                    "reference_answer": "",
                }
                # Upsert by question (avoid duplicates when iterating quickly).
                existing_idx: int = -1
                curr_rows: list[dict[str, Any]] = list(cast(list[dict[str, Any]], st.session_state.manual_rows))
                for i, r in enumerate(curr_rows):
                    if str(r.get("question", "")) == str(row["question"]):
                        existing_idx = i
                        break

                if existing_idx < 0:
                    curr_rows.append(row)
                else:
                    curr_rows[existing_idx] = row

                st.session_state.manual_rows = curr_rows
                manual_path.write_text(
                    json.dumps(curr_rows, ensure_ascii=False, indent=2),
                    encoding="utf-8-sig",
                )
                st.success(f"Kaydedildi. Toplam: {len(curr_rows)}")

                if save_next_clicked:
                    # Advance the queue and clear hits to reduce clicks.
                    idx = int(st.session_state.get("manual_candidate_idx", 0))
                    manual_candidates = cast(list[dict[str, Any]], st.session_state.manual_candidates)
                    if manual_candidates and idx < len(manual_candidates):
                        cur = manual_candidates[idx]
                        st.session_state.eval_question = str(cur.get("question", ""))
                        hint_val = cur.get("hint")
                        if isinstance(hint_val, dict):
                            _hint_dict: Dict[str, Any] = cast(Dict[str, Any], hint_val)
                            st.session_state.manual_current_hint_source = str(_hint_dict.get("source", ""))
                        else:
                            st.session_state.manual_current_hint_source = ""
                        st.session_state.manual_candidate_idx = idx + 1
                    st.session_state.eval_hits = []

        for h in hits[:10]:
            _score: float = float(h.get("score", h.get("rrf_score", 0)) or 0)
            st.write(f"- `{h.get('chunk_id','')}` score={_score:.4f}")
            _text_full = str(h.get("text", ""))
            st.write(_text_full[:800])  # type: ignore[index]

    st.markdown("### Dosya")
    manual_rows = cast(list[dict[str, Any]], st.session_state.manual_rows)
    st.write(f"Manual eval dosyasi: `{manual_path}` (toplam {len(manual_rows)} soru)")

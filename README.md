# AcademIQ — Hybrid RAG (Dense + BM25) ile Akademik PDF Soru-Cevap & Özetleme

AcademIQ; PDF’lerden içerik çıkaran, dil tespiti yapan, **FAISS dense retrieval** + **BM25 lexical retrieval** + **RRF (Reciprocal Rank Fusion)** ile **hybrid retrieval** uygulayan ve isteğe bağlı olarak LLM ile (Ollama/Groq) **RAG tabanlı cevap üreten** bir akademik asistan projesidir.

> Bu repo “ders projesi / demo” odaklıdır: Streamlit arayüzü, indeksleme–retrieval pipeline’ı ve ölçümleme (MRR/Recall/Hit@K) birlikte gelir.

---

## İçindekiler

- [Özellikler](#özellikler)
- [Mimari (Pipeline)](#mimari-pipeline)
- [Kullanılan Teknikler](#kullanılan-teknikler)
- [Değerlendirme (Metrikler)](#değerlendirme-metrikler)
- [Kurulum](#kurulum)
- [Çalıştırma](#çalıştırma)
- [Komutlar (CLI)](#komutlar-cli)
- [Konfigürasyon (ENV)](#konfigürasyon-env)
- [Deploy / Vercel Notları](#deploy--vercel-notları)
- [Proje Yapısı](#proje-yapısı)

---

## Özellikler

- PDF yükle → **Soru sor** → kaynak chunk’larıyla cevap üret (RAG)
- PDF yükle → **Özet çıkar**
- Çok dilli (EN/TR): soru dili otomatik tespiti + dil bazlı indeks seçimi
- Retrieval modları:
  - `dense`: embedding + FAISS
  - `lexical`: BM25
  - `hybrid`: dense + BM25 sonuçlarını **RRF** ile birleştirir
- Değerlendirme:
  - Retrieval benchmark (MRR, Hit@K, Recall@K, NDCG@5, MAP@5)
  - Manual eval builder (Streamlit içinde anotasyon aracı)
  - (Opsiyonel) Uçtan uca `val_test.py` (LLM cevapları + metrikler)

---

## Mimari (Pipeline)

1) **Ingest (PDF → Text)**
   - `PyMuPDF (fitz)` ile sayfa bazlı metin çıkarma
   - Metin temizleme (soft hyphen vb.)

2) **Chunking**
   - Karakter tabanlı, separator öncelikli (paragraph → newline → sentence → space) chunking
   - `chunk_size` ve `chunk_overlap` ile kontrol edilir

3) **Indexing (Embeddings + FAISS)**
   - `sentence-transformers` ile chunk embedding
   - `faiss-cpu` ile ANN vektör arama
   - Dil bazlı index key: `{model}_en`, `{model}_tr`

4) **Retrieval**
   - Dense arama: FAISS top-k
   - Lexical arama: BM25 (chunk metni üzerinde)
   - Hybrid: dense + lexical listelerini **RRF** ile fuse eder

5) **(Opsiyonel) Rerank**
   - Cross-encoder reranker ile (top-N) yeniden sıralama

6) **Answer Generation (RAG)**
   - Prompt içine top-k chunk’lar context olarak eklenir
   - Backend:
     - **Ollama** (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`)
     - **Groq** (`GROQ_API_KEY`)

---

## Kullanılan Teknikler

- **Dense retrieval:** SentenceTransformers embedding + FAISS
- **Sparse retrieval:** BM25 (lexical matching)
- **Hybrid retrieval:** Reciprocal Rank Fusion (RRF) ile rank-based birleştirme
- **Dil farkları:** TR/EN indeks ayrımı (hybrid/lexical modlarda cross-language arama genelde zararlı)
- **Evaluation:** MRR / Hit@K / Recall@K / NDCG@5 / MAP@5 + dil bazlı kırılım

---

## Değerlendirme (Metrikler)

En güncel retrieval raporu:
- `evaluation/results/metrics_report_20260413_231453.md`
- Ground-truth: `evaluation/manual_ground_truth.json` (200 soru: 100 EN + 100 TR)

### En iyi kombinasyon (Overall)

Model: `paraphrase-multilingual-MiniLM-L12-v2+hybrid`

| Metric | Value |
|---|---:|
| MRR | 0.843250 |
| Hit@5 | 0.895 |
| P@1 | 0.810 |
| Recall@5 | 0.895 |
| NDCG@5 | 0.856221 |
| MAP@5 | 0.843250 |

### Dil bazlı kırılım (EN vs TR)

Model: `paraphrase-multilingual-MiniLM-L12-v2+hybrid`

| Language | Questions | P@1 | Recall@5 | Hit@5 | MRR | NDCG@5 |
|---|---:|---:|---:|---:|---:|---:|
| EN | 100 | 0.890 | 0.960 | 0.960 | 0.920333 | 0.930415 |
| TR | 100 | 0.730 | 0.830 | 0.830 | 0.766167 | 0.782026 |

> Not: Bu metrikler **retrieval** kalitesidir. LLM cevabının “faithfulness / hallucination” durumunu doğrudan ölçmez.

---

## Kurulum

Önerilen Python: **3.11 veya 3.12** (bu repo Windows’ta geliştirildi).

```bash
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

---

## Çalıştırma

### Streamlit (Demo UI)

```bash
.\.venv\Scripts\streamlit run app.py
```

### Uçtan uca validasyon (opsiyonel)

LLM olmadan (sadece retrieval + similarity proxy):

```bash
.\.venv\Scripts\python.exe evaluation\val_test.py --backend none --retrieval hybrid --limit 50
```

Ollama ile:

```bash
set OLLAMA_MODEL=mistral
.\.venv\Scripts\python.exe evaluation\val_test.py --backend ollama --retrieval hybrid --limit 50
```

Groq ile:

```bash
set GROQ_API_KEY=...
.\.venv\Scripts\python.exe evaluation\val_test.py --backend groq --retrieval hybrid --limit 50
```

---

## Komutlar (CLI)

Retrieval benchmark (çoklu model/konfigürasyon çalıştırır):

```bash
.\.venv\Scripts\python.exe academiq_single.py run-retrieval-eval --gt evaluation\manual_ground_truth.json --top-k 5
```

Metrik raporu (Markdown) üretimi:

```bash
.\.venv\Scripts\python.exe academiq_single.py write-metrics-report
```

---

## Konfigürasyon (ENV)

### LLM

- `GROQ_API_KEY`: Groq backend için zorunlu
- `OLLAMA_BASE_URL`: default `http://localhost:11434`
- `OLLAMA_MODEL`: default `mistral`

### Dizinler

İsterseniz `.env` ile dizinleri override edebilirsiniz:

- `DATA_DIR` (default: `data`)
- `VECTORSTORE_DIR` (default: `vectorstore`)
- `MODELS_DIR` (default: `models`)
- `EVALUATION_DIR` (default: `evaluation`)

### Türkçe BM25 (opsiyonel)

Varsayılan davranış, benchmark stabil kalsın diye “legacy”dir.
Türkçe BM25 normalizasyonunu açmak için:

- `ACADEMIQ_TR_BM25_LOWER=turkish`  (TR I/İ casing)
- `ACADEMIQ_TR_BM25_STOPWORDS=1`   (TR stopword filtreleme)
- `ACADEMIQ_TR_BM25_STEM=1`        (NLTK Snowball TR stemming)

---

## Deploy / Vercel Notları

### Gerçekçi beklenti

Bu proje; `torch`, `sentence-transformers`, `faiss-cpu` gibi **büyük** bağımlılıklar ve **dosya tabanlı FAISS index** kullandığı için:

- **Vercel Serverless** üzerinde (cold start, package size, runtime limit, ephemeral filesystem) doğrudan çalıştırmak genellikle **zor/kararsız** olur.
- En iyi pratik: **Vercel sadece frontend**; backend’i ayrı bir “container host” (Render/Fly.io/AWS/GCP) üzerinde çalıştırmak.

Bu nedenle “Vercel’e push” için iki pratik seçenek var:

1) **Vercel yalnızca landing / tanıtım sayfası** (README + demo linkleri)
2) **Vercel frontend + ayrı backend** (bu repo backend olarak container’da çalışır)

### Önerilen deploy seçenekleri

1) **Streamlit Cloud / HF Spaces**: UI + backend tek yerde (en hızlı demo)
2) **Docker ile Render/Fly.io**: tam kontrol + persistent disk ile `vectorstore/` saklama
3) **Vercel (Frontend) + Backend ayrı**:
   - Vercel’de Next.js UI
   - Backend’de bu repo (Docker) + REST API (FastAPI gibi)

### Docker ile çalıştırma (deploy için temel)

Bu repo bir `Dockerfile` içerir:

```bash
docker build -t academiq .
docker run --rm -p 8501:8501 academiq
```

> Not: Eğer production’da `vectorstore/` ve `data/` kalıcı olmalıysa, container host’ta **persistent disk** kullanın ve bu klasörleri volume olarak mount edin.

### Vercel’e “doğrudan Streamlit” neden uygun değil?

Streamlit bir web server’ıdır ve uzun süre yaşayan bir süreç ister. Vercel’in tipik çalışma modeli ise serverless (istek bazlı kısa ömürlü) olduğundan:

- model/FAISS yükleme süreleri cold-start’ta çok büyür,
- paket boyutu limitlerine takılabilir,
- dosya sistemi kalıcı olmadığı için `vectorstore/` tutmak zorlaşır.

Bu yüzden Vercel’i, ya sadece “frontend/landing” olarak kullanmak ya da backend’i ayrı bir host’ta tutmak en sağlıklı yaklaşımdır.

---

## Proje Yapısı

```
.
├─ app.py                  # Streamlit demo
├─ academiq_single.py       # Tüm pipeline (monolith)
├─ config/
│  └─ requirements.txt
├─ data/                    # raw PDFs + chunk çıktıları
├─ vectorstore/             # FAISS index + chunk metadata json
├─ evaluation/
│  ├─ ground_truth.json
│  ├─ manual_ground_truth.json
│  ├─ results/
│  └─ val_test.py
└─ models/                  # fine-tuned modeller / checkpointler
```

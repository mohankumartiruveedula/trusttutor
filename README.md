# TrustTutor

A study tutor that answers **only from the material you give it**, cites the
file and page for every claim, and refuses when the material does not contain
the answer. **No source, no answer.**

Status: Week 1 (baseline RAG with page citations), Week 2 (trust layer:
hybrid search, re-ranker, refusal gates 1 and 2, evidence panel) and the
claim-level verifier (gate 3) and Learn mode (v2) are done.

---

## 1. Set up on Windows (one time, about 15 minutes)

You need **Python 3.10 to 3.13** (tested on Mohan's PC with Python 3.13 + torch 2.7.1 CUDA 11.8),
**Node.js 20 or newer**, and an internet connection for the first run.

Open **PowerShell** (or Anaconda Prompt) in this folder:

```powershell
cd "C:\Users\mk069\BE\MAJOR PROJECT\TrustTutor"

# 1) virtual environment
python -m venv .venv
.venv\Scripts\activate
# (Anaconda instead: conda create -n trusttutor python=3.11 -y ; conda activate trusttutor)

# 2) PyTorch with CUDA for the RTX 4050. If this command fails, copy the current
#    one for Windows + pip + CUDA from https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu126

# 3) everything else
pip install -r requirements.txt

# 4) your settings: copy the template, then put your Gemini key in .env
copy .env.example .env
notepad .env
```

Get a free Gemini key at <https://aistudio.google.com/apikey> and paste it after
`GEMINI_API_KEY=`. A Groq key (<https://console.groq.com/keys>) is optional.

```powershell
# 5) check that the GPU, the models and the LLM work (downloads ~1.3 GB of models the first time)
python scripts\check_setup.py

# 6) build the React front end
cd web
npm install
npm run build
cd ..
```

**Optional:** Tesseract OCR for scanned PDFs. Install it from the UB Mannheim
build (<https://github.com/UB-Mannheim/tesseract/wiki>), then set
`TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe` in `.env`.
Typed PDFs work without it.

## 2. Run it

```powershell
.venv\Scripts\activate
uvicorn api.main:app --port 8000
```

Open <http://localhost:8000>. (Or double-click `start.bat`.)

API docs, where every endpoint can be tried from the browser: <http://localhost:8000/docs>.

**While changing the front end**, run two terminals instead, so edits reload instantly:

```powershell
uvicorn api.main:app --reload --port 8000     # terminal 1
cd web; npm run dev                           # terminal 2, open http://localhost:5173
```

## 3. Load the Operating Systems test material

The test subject is Operating Systems, using the free textbook
*Operating Systems: Three Easy Pieces* (Arpaci-Dusseau,
<https://pages.cs.wisc.edu/~remzi/OSTEP/>).

```powershell
python scripts\download_ostep.py
python scripts\ingest.py "Operating Systems" material\ostep --type textbook
```

Then add the OU syllabus and past papers from the **Library** page (choose the
type *Syllabus* or *Past paper* before uploading). Any other material works the
same way: create a collection per subject and upload PDF, TXT or Markdown files.

## 4. Demo flow for the evaluation (about 3 minutes)

1. **Library:** show the Operating Systems collection, files, pages and chunk counts; upload one more file live.
2. **Ask** (TrustTutor mode, *5 marks*): "Explain how a TLB speeds up paging."
   Point at the citation chips; click one to highlight the passage and open the PDF at that page.
3. **Claim check and evidence panel:** open "Claim check" under the answer to show each claim
   verified against its source (gate 3); the right panel shows re-ranker, vector and BM25 scores.
4. **Refusal:** ask "How does TCP slow start work?" The answer is refused at **Gate 1**, and no LLM call is made.
5. **Contrast:** ask the same question in *LLM only* mode. It answers confidently without any source.
   That is the problem TrustTutor solves.
6. **History:** every question with its verdict, which feeds the evaluation.

## 4b. Learn mode

**Learn** tab, for a subject you have not studied yet:

1. **Topic map**: the LLM reads a page index of each file (heading + first words of every page)
   and builds Units -> Topics with page ranges, named the way a syllabus would. Works on messy
   lecture notes where PDF headings are junk. Built once per set of files, then cached; falls
   back to PDF headings if the LLM is unavailable. The map is saved, so topics keep their place
   until the material changes (a failed LLM call is retried on the next map load).
2. **Lesson plan**: for a topic, the LLM lists every concept on its pages (3 to 8), in page order.
3. **Lesson (opens when you click a topic)**: one section per planned concept (explanation + the source's own example),
   then a recap. The "In this lesson" checklist shows which concepts survived the claim check.
   Cited and claim-checked like Exam Prep answers.
4. **Start Quiz**: one question per concept from the same plan, so the quiz only asks what the
   lesson taught. Each answer is NLI-checked against its source before it is shown. Pick a whole
   unit to get a unit quiz (one concept from each topic).
5. **Revise what I missed**: re-teaches only the concepts you got wrong. A topic under 60% is
   listed under "Revise these".
6. **Final test**: locked until every topic has a finished quiz (any score; progress bar in the
   sidebar). Then up to 15 questions over the whole subject, one concept from each topic, weakest
   topics first, each checked against the book. Pass mark 60%; every retake draws new concepts.

## 5. How it works

```
Upload -> read text (PyMuPDF, OCR for scans) -> chunk by headings, keep file + page
       -> embed (bge-small, GPU) -> FAISS index        (+ BM25 built from the same chunks)

Question -> spell out short forms (DSA -> Data Structures and Algorithms; from the material + a built-in list)
         -> vector top 20 + BM25 top 20 -> Reciprocal Rank Fusion
         -> cross-encoder re-ranker (bge-reranker-base) keeps the best 5
         -> still weak? one LLM call rewrites it in textbook terms (must keep every content word), keep the better search
         -> Gate 1: best score < REFUSE_THRESHOLD ?  refuse, no answer written
         -> LLM with numbered sources [S1]..[S5], strict "use only these" prompt
         -> Gate 2: model says NOT_FOUND, or cites nothing ?  refuse
         -> Gate 3: NLI model (deberta-v3 NLI) checks every claim against the source it cites;
                    under 60% supported ?  refuse, otherwise flag the unsupported claims
         -> answer with citations (file, page, section) and a claim-check list
```

Three modes, chosen on the Ask page, are the three systems compared on slide 10:

| Mode | System | Retrieval | Re-rank | Refusal |
| --- | --- | --- | --- | --- |
| LLM only | A | none | no | no |
| Basic RAG | B | vector top 5 | no | no |
| TrustTutor | C | hybrid (vector + BM25, RRF) | yes | gates 1, 2 and 3 |

## 6. Project structure

```
trusttutor/            core library (no web code)
  config.py            every setting; overridden by .env
  llm/base.py          one wrapper for Gemini, Groq and Ollama: cache, rate limit, retries
  models.py            embedder and re-ranker, loaded once onto the GPU
  ingest/readers.py    PDF (with page numbers, heading detection, OCR) and TXT/MD reading
  ingest/chunker.py    heading-aware chunks with overlap
  ingest/indexer.py    ingest a file, build the FAISS index per collection
  retrieve/search.py   vector search, BM25, RRF fusion, re-ranking
  answer/prompts.py    prompt text for systems A, B and C
  answer/pipeline.py   the answer pipeline and refusal gates
  answer/verify.py     gate 3: split the answer into claims, check each with an NLI model
  store/db.py          SQLite: collections, documents, chunks, answer log, LLM cache
api/main.py            FastAPI endpoints (+ serves the built React app)
web/                   React + Vite + TypeScript + Tailwind front end
eval/questions.csv     test questions (replace the 5 examples with your 100)
eval/run_eval.py       runs A, B and C and prints recall@5 and refusal rates
scripts/               check_setup, ingest, download_ostep
tests/                 pytest tests (run: python -m pytest)
data/                  database, uploads and indexes (created on first run)
```

## 7. Evaluation

`eval/questions.csv` holds the test set: 20 questions on the OSTEP chapters, 14 answerable
(each with the chapter file and page that answers it, and a reference answer written from
the book) and 6 off-syllabus. Run the three systems on it:

```powershell
python -m eval.run_eval --collection "Operating Systems"
```

| System | What it is |
| --- | --- |
| A. LLM only | the question goes straight to Gemini, no book |
| B. Basic RAG | vector top 5, plain prompt, no re-ranker, no refusal, no claim check |
| C. TrustTutor | hybrid search + re-ranker + 3 refusal gates + claim check |

Metrics, all computed automatically:

- **Retrieval recall@5**: the right chapter and page is in the top 5 passages.
- **Answer accuracy**: Gemini marks each answer CORRECT (1) / PARTIAL (0.5) / WRONG (0) against
  the reference answer; a refused answerable question counts 0. Marks can be corrected by hand
  in the per-system CSV. Add `--no-judge` to skip this and save API calls.
- **Claims supported by textbook**: every answer, from every system, is split into claims and
  checked by the same NLI model against the best 8 textbook passages for that question.
- **Off-syllabus correctly refused** and **answerable wrongly refused**.

Results go to `eval/results/`: one CSV per system and `<time>_summary.md`, the table for the
slides. A full run makes about 100 Gemini calls (~9 minutes at 12 per minute). Every LLM call
is cached, so a re-run only calls the API for questions or answers that changed.

## 8. Troubleshooting

| Problem | Fix |
| --- | --- |
| `check_setup` says CUDA not available | Reinstall torch with the CUDA command from pytorch.org (step 2). |
| `WinError 1114 ... c10.dll` when importing torch | That torch build does not load on this PC. Use a Python where torch already works (here: the main Python 3.13 with torch 2.7.1+cu118) and `pip install -r requirements.txt` into it. |
| `check_setup` stops silently after the PyTorch line | Run `python -X faulthandler scripts\check_setup.py`. If the trace ends in `optree`, run `pip install -U optree` or `pip uninstall -y optree`. |
| First answer takes ~15 s | The models load at server start; wait for "Models loaded and warmed up." in the terminal before the demo. |
| Section names look wrong after an update to the PDF reader | Rebuild: `python scripts\ingest.py "Operating Systems" material\ostep --type textbook --fresh` |
| Gemini returns 404 for the model | Model names change. Set `GEMINI_MODEL` in `.env` to a current Flash-Lite name from <https://ai.google.dev/gemini-api/docs/models>. |
| Gemini or Groq returns 429 | Free-tier limit reached: lower `LLM_RPM`, wait, or switch `LLM_PROVIDER`. |
| Too many refusals, or none | Adjust `REFUSE_THRESHOLD` (gate 1, default 0.20) or `VERIFY_MIN_SUPPORTED` (gate 3, default 0.6) using the dev questions. |
| A scanned PDF shows 0 chunks | Install Tesseract and set `TESSERACT_CMD`. |
| Offline demo | Install Ollama, run `ollama pull llama3.2:3b`, set `LLM_PROVIDER=ollama`. |

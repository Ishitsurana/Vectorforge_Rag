# Project Vectorforge: CampusHelp AI — Lab Log

## 1. Stage 2: Retrieval Comparison (4 Test Queries)

Knowledge base: `campus_handbook.txt` (99 chunks, `chunk_size=500`, `chunk_overlap=50`).

| Question | Keyword result (good / okay / bad) | Semantic result (good / okay / bad) | Hybrid result (good / okay / bad) | Winner | One-line reason |
| --- | --- | --- | --- | --- | --- |
| **Q1 (Exact-match):** *"What is Form F1.3 used for?"* | **okay** (`chunk_56`, `chunk_96`, `chunk_58`) | **okay** (`chunk_58`, `chunk_56`, `chunk_96`) | **okay** (`chunk_56`, `chunk_58`, `chunk_96`) | **Keyword** | All three retrieved `chunk_96` (Form F1.3) in Top-3, with Keyword ranking it higher (#2 vs #3). |
| **Q2 (Conceptual):** *"What happens if I miss my final exam because I am sick?"* | **bad** (`chunk_48`, `chunk_25`, `chunk_15`) | **good** (`chunk_47`, `chunk_46`, `chunk_45`) | **good** (`chunk_47`, `chunk_15`, `chunk_48`) | **Semantic / Hybrid** | Semantic & Hybrid matched meaning ("final exam / sick" → "end-semester examination on medical grounds" in `chunk_47` #1), while Keyword missed `chunk_47`. |
| **Q3 (Mixed):** *"What happens if I get an FA grade in a course and how do I clear it?"* | **good** (`chunk_25`, `chunk_48`, `chunk_32`) | **good** (`chunk_32`, `chunk_31`, `chunk_54`) | **good** (`chunk_32`, `chunk_31`, `chunk_48`) | **Hybrid** | Keyword caught `chunk_25` (FA definition) while Semantic caught `chunk_31`/`chunk_32` (re-registration rules); Hybrid surfaced the actionable repeat rule at #1. |
| **Q4 (Standard factual):** *"What is the hostel curfew time?"* | **good** (`chunk_93`, `chunk_86`, `chunk_10`) | **good** (`chunk_93`, `chunk_91`, `chunk_85`) | **good** (`chunk_93`, `chunk_86`, `chunk_91`) | **Tie (Hybrid safest)** | All three ranked `chunk_93` (9:00 PM hostel entry rule) #1. |

---

## 2. Stage 4: Live Stress-Test Analysis

1. **Give one example where No RAG hallucinated, and explain how RAG fixed it.**
   - *Question tested:* `"what is hostel curfew timing ?"` (and `"who won 2020 world cup ?"`)
   - *No RAG (Vanilla LLM) answer:* On `"what is hostel curfew timing ?"`, the Vanilla LLM admitted it didn't know which university was meant and guessed generic curfew ranges (*10:00 PM – 11:30 PM*, *9:30 PM – 10:30 PM*, etc.)—all wrong for NITK. (Similarly, on `"who won 2020 world cup ?"`, it hallucinated that a 2020 ICC T20 World Cup was played in India and won by England.)
   - *Hybrid RAG answer:* `"The hostel curfew is 9:00 PM every day. Students must be inside their hostel by that time. (Chunk 93)"`
   - *How RAG fixed it:* Hybrid search retrieved `chunk_93` (Section 8.6 Hostel Entry Time) and injected it into the grounded system prompt, forcing the LLM to state the exact 9:00 PM rule and cite `Chunk 93` instead of guessing.

2. **Where did Keyword beat Semantic? Where did Semantic beat Keyword? How did Hybrid perform?**
   - **Keyword beat Semantic:** On **Q1** (*"What is Form F1.3 used for?"*), BM25 ranked `chunk_96` (which explicitly lists Form F1.3) higher (#2) than Semantic (#3) because exact form codes have strong lexical signal.
   - **Semantic beat Keyword:** On **Q2** (*"What happens if I miss my final exam because I am sick?"*), Semantic ranked `chunk_47` #1 by matching the *meaning* of "final exam" and "sick" to "end-semester examination on medical grounds", whereas Keyword missed `chunk_47` completely.
   - **Hybrid performance:** Using Reciprocal Rank Fusion (`1 / (60 + rank)`), Hybrid consistently kept the best chunk at #1 on Q2, Q3, and Q4 and included `chunk_96` in Top-3 on Q1, making it the most reliable all-rounder.

3. **Did the app safely refuse the unanswerable question? Why or why not?**
   - *Unanswerable question tested:* `"who won 2020 world cup ?"`
   - *Observed answer (Hybrid Search):* `"I could not find this information in the campus handbook."`
   - *Why:* Even though the LLM knew World Cup details from pretraining (as seen in No RAG mode), the retrieved chunks (`chunk_88`, `chunk_47`, `chunk_1`) contained only NITK hostel/exam rules, and the strict grounding instruction in `backend.py` forced the model to refuse rather than answer from outside knowledge.

---

## 3. Reading Reflection (Gao et al., 2023/2024 — Section II: Overview of RAG)

- **Naive RAG's 3-step pipeline (Indexing → Retrieval → Generation):** Section II breaks Naive RAG into Indexing (chunking and embedding text into a vector store), Retrieval (fetching top-$k$ similar chunks), and Generation (feeding query + context to an LLM). In CampusHelp AI, `retriever.py` handles Indexing (`chunk_size=500`, `overlap=50` into ChromaDB + BM25) and Retrieval (`k=3`), while `backend.py` handles Generation via the grounded prompt.
- **Why systems move from Naive RAG to Advanced/Hybrid Retrieval:** Section II notes that Naive RAG's single-vector retrieval suffers from low precision/recall on exact terms or mismatched phrasing. Our Stage 2 test confirmed this: BM25 failed on paraphrased Q2, while dense vectors ranked exact form code Q1 lower; combining them with RRF (`hybrid_search`) acted as a post-retrieval fusion step that improved reliability.
- **Grounded Generation & Hallucination Control:** Section II highlights that Generation relies on prompt engineering to constrain the LLM to retrieved evidence and reduce hallucination. Adding the explicit refusal rule (*"Answer using ONLY the provided context... If the answer is not in the context, reply: 'I could not find this information in the campus handbook.'"*) in `backend.py` directly implements this principle.

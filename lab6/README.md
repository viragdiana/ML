# Lab 6 – Mini RAG system

I build a small RAG system that answers questions about Machine Learning using only the course books. A question goes through these steps:

1. **Input guardrails:** I first check the question against a list of blocked words, so obviously inappropriate messages are refused before any model runs.
2. **Retrieval:** the fine-tuned `all-MiniLM-L6-v2` finds the 5 most similar chunks from the books (part A).
3. **Topic check:** I use the score of the best chunk and an LLM classifier (`UNSAFE`, `OFF_TOPIC`, `SAFE_ON_TOPIC`) to decide if the question is about the course.
4. **Generation:** `Qwen2.5-3B-Instruct` with a LoRA adapter, fine-tuned on the books, answers only from the retrieved chunks (part B).
5. **Output guardrails:** I also check the generated answer, so the model can't output inappropriate content either.
6. **LLM-as-a-Judge:** `Qwen2.5-1.5B-Instruct` scores the answer from 1 to 5 for correctness, completeness and faithfulness (part B).

I use the judge model for the guardrail classifier too, because this way I don't need a third model on the GPU. Every blocked message is written to `logs/flagged.jsonl`, and after 3 inappropriate messages the user is blocked until the app is restarted.

I chose Qwen2.5-3B instead of Mistral-7B because Mistral-7B needs about 14.5 GB in bf16, while my GPU (RTX 5070) has 12 GB. The 3B generator and the 1.5B judge together need about 9.5 GB, so both fit on the GPU at the same time.

## How to run (from `lab6/`)

| Step | Command |
|---|---|
| Put the PDFs in `data/sources/` | |
| Chunking, fine-tuning embeddings, index | `python -m rag.build` |
| Compare base vs fine-tuned embeddings, threshold for off-topic | `python -m rag.eval_retrieval` |
| Fine-tuning the LLM (LoRA) | `python -m llm.finetune` |
| End-to-end tests | `python -m app.tests --tag v1` |
| Chat GUI | `python -m app.gui` |

## Results

*(to fill in after the run on the PC: guardrail decisions from `results/tests_v1.csv`, judge scores, what changed between the prompt versions)*
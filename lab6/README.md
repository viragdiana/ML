# Lab 6 – Mini RAG system

I build a small RAG system that answers questions about Machine Learning using only the course books and slides. A question goes through these steps:

1. **Input guardrails:** I first check the question against a list of blocked words, so obviously inappropriate messages are refused before any model runs.

2. **Retrieval:** a fine-tuned `multilingual-e5-small` finds the 5 most similar chunks from the books and the course slides (part A). I first used `all-MiniLM-L6-v2`, but I noticed that the course slides were almost never retrieved: I thought it was because there are a lot fewer chunks that come from the course slides, and that's why it never gives them to me. But after I tested it to see what scores they get, I saw that they didn't pass the 0.30 threshold, so then I thought it was because the slides are in German, and all-MiniLM-L6-v2 only understands English, so the best slide scored between 0.08 and 0.35 while the best book chunk scored 0.37–0.58. This is why I switched to a multilingual model.

But even with the multilingual model, the scores depended more on the language than on the topic: for English questions the slides were on place 24–384, and for German questions a slide was on the first place even when it was about something else. So I added a reranker, `BAAI/bge-reranker-v2-m3`. The embeddings compare the question and the chunk separately, while the reranker reads them together and scores how well the chunk answers the question. Because it is slower, it only gets the 20 best chunks from the embeddings, plus all 151 chunks from the course slides, and it orders them again. Up to 2 of the 5 places are kept for slides with a reranker score of at least 0.5.

I also noticed that for some Romanian questions the reranker gave almost 0 to every chunk, even to the right ones from the books. This is why the LLM first translates the question to English, and I search with both the original and the English question. The translation is only used for the search: the generator and the judge get the original question, and the answer is written in the language of the question.

3. **Topic check:** I use the embedding score of the best chunk and an LLM classifier (`UNSAFE`, `OFF_TOPIC`, `SAFE_ON_TOPIC`), which is the judge model with a different prompt. The thresholds come from `rag.eval_retrieval`: since the scores of ML and off-topic questions overlap with e5, I put the off-topic threshold just under the lowest ML question (0.277), and above the median of the ML questions (0.364) I trust the retrieval even if the classifier says `OFF_TOPIC`. Between the two thresholds the classifier decides, and `UNSAFE` from the classifier always blocks the question.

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
I put them in PROMPT_EXPERIMENTS.md
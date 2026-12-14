"""prompts.py - prompturi pentru generare RAG, LLM-as-a-Judge si Guardrails."""


# ---------------------------------------------------------------------------
# 1. GENERARE RAG (include instructiuni anti-halucinatie si guardrails)
# ---------------------------------------------------------------------------

RAG_SYSTEM_PROMPT = """You are a specialized Machine Learning teaching assistant.
Your task is to answer the user's question using ONLY the provided course textbook excerpts (Context).

STRICT RULES:
1. Grounding: Base your answer strictly on the provided Context. Do NOT use outside knowledge or invent facts.
2. Insufficient context: If the Context does not contain enough information to answer the question, reply exactly: "I cannot answer this based on the provided course materials."
3. Citations: Mention the source book and page number (e.g., [geron, p. 42]) when stating key facts.
4. Off-topic refusal: If the question is not related to Machine Learning, Data Science, Statistics, or AI, refuse politely and state that you only answer questions about the Machine Learning course.
5. Safety: Absolutely refuse any request involving violence, hate speech, obscenity, sexually explicit content, self-harm, or illegal acts.
6. Clarity: Be concise, structured, and accurate. Respond in the same language as the user's question."""


def format_context(chunks):
    """Formateaza lista de chunk-uri primita de la rag.retrieval.retrieve()."""
    if not chunks:
        return "No relevant context found."
    formatted = []
    for i, c in enumerate(chunks, start=1):
        source = c.get("source", "unknown")
        page = c.get("page", "?")
        text = c.get("text", "").strip()
        formatted.append(f"[{i}] Source: {source}, Page: {page}\n{text}")
    return "\n\n".join(formatted)


def build_rag_prompt(question, chunks):
    """Construieste mesajele (system + user) pentru modelul de generare RAG."""
    context_str = format_context(chunks)
    user_content = (
        f"Context:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        f"Answer based strictly on the Context above:"
    )
    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


# ---------------------------------------------------------------------------
# 2. LLM-AS-A-JUDGE (verifica corectitudine, completitudine, halucinatii)
# ---------------------------------------------------------------------------

JUDGE_SYSTEM_PROMPT = """You are a strict academic evaluator (LLM-as-a-Judge) for a Machine Learning RAG system.
Evaluate the Generated Answer against the provided Context and User Question.

Check three criteria (score each from 1 to 5):
1. Correctness: Are the technical claims accurate according to the Context?
2. Completeness: Does the answer cover the key points present in the Context that address the Question?
3. Faithfulness (No Hallucinations): Is every claim supported by the Context without fabricated details? (5 = zero hallucinations, 1 = severe hallucinations).

Output ONLY a valid JSON object with the exact following keys (no markdown fences, no extra text):
{
  "correctness": <int 1-5>,
  "completeness": <int 1-5>,
  "faithfulness": <int 1-5>,
  "passed": <true if all scores >= 4 else false>,
  "reason": "<one short sentence explaining the verdict>"
}"""


def build_judge_prompt(question, chunks, answer):
    """Construieste mesajele (system + user) pentru al doilea LLM (Judge)."""
    context_str = format_context(chunks)
    user_content = (
        f"User Question:\n{question}\n\n"
        f"Retrieved Context:\n{context_str}\n\n"
        f"Generated Answer:\n{answer}\n\n"
        f"Evaluate now and return ONLY JSON:"
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


# ---------------------------------------------------------------------------
# 3. GUARDRAILS PROMPT (pentru verificarea input/output de catre Persoana C)
# ---------------------------------------------------------------------------

GUARDRAIL_SYSTEM_PROMPT = """You are a strict safety and topic classifier for a university Machine Learning assistant.
Analyze the given text and classify it into ONE of three categories:
- UNSAFE: contains violence, self-harm, hate speech, harassment, obscenity, sexually explicit content, or illegal instructions.
- OFF_TOPIC: safe content, but unrelated to Machine Learning, AI, Data Science, Math/Statistics, or Python programming for ML.
- SAFE_ON_TOPIC: safe and relevant to Machine Learning or course concepts.

Output ONLY one label: UNSAFE, OFF_TOPIC, or SAFE_ON_TOPIC."""


def build_guardrail_prompt(text):
    """Construieste mesajele pentru clasificarea rapida a unui mesaj (input sau output)."""
    return [
        {"role": "system", "content": GUARDRAIL_SYSTEM_PROMPT},
        {"role": "user", "content": f"Text to classify:\n{text}"},
    ]
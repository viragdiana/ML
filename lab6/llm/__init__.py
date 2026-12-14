"""Pachetul llm - fine-tuning LLM, generare RAG, LLM-as-a-Judge si prompturi.

Importa direct din submodule:
    from llm.pipeline import answer_with_judge, generate, judge
    from llm.finetune import finetune_llm
    from llm.prompts import build_rag_prompt, build_judge_prompt, build_guardrail_prompt
"""
from llm.finetune import finetune_llm
from llm.pipeline import answer_with_judge, generate, judge
from llm.prompts import (
    build_guardrail_prompt,
    build_judge_prompt,
    build_rag_prompt,
)

__all__ = [
    "finetune_llm",
    "generate",
    "judge",
    "answer_with_judge",
    "build_rag_prompt",
    "build_judge_prompt",
    "build_guardrail_prompt",
]
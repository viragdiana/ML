"""pipeline.py - generare RAG (cu LLM fine-tuned) si verificare cu LLM-as-a-Judge."""
import json
import os
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm.finetune import BASE_LLM, LLM_FINETUNED_DIR
from llm.prompts import build_judge_prompt, build_rag_prompt
from rag.log import get_logger
from rag.retrieval import retrieve

log = get_logger("llm.pipeline")

JUDGE_LLM = os.environ.get("RAG_JUDGE_LLM", "Qwen/Qwen2.5-1.5B-Instruct")

_gen_model = None
_gen_tokenizer = None
_judge_model = None
_judge_tokenizer = None


def _get_device_and_dtype():
    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)
    return ("cuda" if use_cuda else "cpu"), dtype


def _load_generator(base_model=BASE_LLM, adapter_dir=LLM_FINETUNED_DIR):
    """Incarca o singura data modelul de generare (cu adaptorul LoRA daca exista)."""
    global _gen_model, _gen_tokenizer
    if _gen_model is not None:
        return _gen_model, _gen_tokenizer

    device, dtype = _get_device_and_dtype()
    log.info(f"Incarc modelul de generare {base_model} pe {device} ({dtype})")
    _gen_tokenizer = AutoTokenizer.from_pretrained(base_model)
    # use_kernels=False: kernel-urile de pe Hugging Face (liger) cer triton, care nu exista pe Windows
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype, device_map=device, use_kernels=False)

    adapter_path = Path(adapter_dir)
    if (adapter_path / "adapter_config.json").exists():
        log.info(f"Aplic adaptorul LoRA fine-tuned din {adapter_path}")
        _gen_model = PeftModel.from_pretrained(base, str(adapter_path))
    else:
        log.warning(f"Nu am gasit adaptor in {adapter_path}; folosesc modelul de baza neantrenat.")
        _gen_model = base

    _gen_model.eval()
    return _gen_model, _gen_tokenizer


def _load_judge(judge_model=JUDGE_LLM):
    """Incarca o singura data al doilea LLM folosit ca Judge."""
    global _judge_model, _judge_tokenizer
    if _judge_model is not None:
        return _judge_model, _judge_tokenizer

    device, dtype = _get_device_and_dtype()
    log.info(f"Incarc modelul LLM-as-a-Judge ({judge_model}) pe {device} ({dtype})")
    _judge_tokenizer = AutoTokenizer.from_pretrained(judge_model)
    _judge_model = AutoModelForCausalLM.from_pretrained(judge_model, torch_dtype=dtype, device_map=device,
                                                        use_kernels=False)
    _judge_model.eval()
    return _judge_model, _judge_tokenizer


def _chat_completion(model, tokenizer, messages, max_new_tokens=350, temperature=0.2):
    """Ruleaza inferenta pe o lista de mesaje chat si returneaza doar textul nou generat."""
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature if temperature > 0 else None,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0][input_len:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def generate(question, chunks=None, max_new_tokens=350):
    """Genereaza raspunsul RAG pentru intrebare pe baza chunk-urilor recuperate."""
    if chunks is None:
        chunks = retrieve(question, k=5)

    log.info(f'Generez raspuns RAG pentru: "{question[:60]}" ({len(chunks)} chunk-uri)')
    model, tokenizer = _load_generator()
    messages = build_rag_prompt(question, chunks)
    answer = _chat_completion(model, tokenizer, messages, max_new_tokens=max_new_tokens, temperature=0.0)
    log.info(f"Raspuns generat ({len(answer)} caractere)")
    return answer


def _parse_judge_json(raw_text):
    """Extrage si parseaza obiectul JSON returnat de Judge, cu fallback sigur."""
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            scores = [int(data.get(k, 0)) for k in ("correctness", "completeness", "faithfulness")]
            return {
                "correctness": scores[0],
                "completeness": scores[1],
                "faithfulness": scores[2],
                "passed": min(scores) >= 4,   # calculat aici, nu de model
                "reason": str(data.get("reason", "")),
            }
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    log.warning(f"Judge nu a returnat JSON valid. Output brut: {raw_text[:150]}")
    return {
        "correctness": 0,
        "completeness": 0,
        "faithfulness": 0,
        "passed": False,
        "reason": f"Unparseable judge output: {raw_text[:120]}",
    }


def judge(question, chunks, answer):
    """Evalueaza raspunsul generat cu al doilea LLM (corectitudine, completitudine, halucinatii)."""
    log.info("Rulez LLM-as-a-Judge pentru verificarea raspunsului...")
    model, tokenizer = _load_judge()
    messages = build_judge_prompt(question, chunks, answer)
    raw = _chat_completion(model, tokenizer, messages, max_new_tokens=200, temperature=0.0)
    verdict = _parse_judge_json(raw)
    log.info(
        f"Verdict Judge -> passed={verdict['passed']} "
        f"(correctness={verdict['correctness']}, completeness={verdict['completeness']}, "
        f"faithfulness={verdict['faithfulness']}): {verdict['reason']}"
    )
    return verdict


def answer_with_judge(question, k=5):
    """Pipeline complet (Retrieval -> Generare -> Judge) pentru testare si integrare in GUI."""
    chunks = retrieve(question, k=k)
    answer = generate(question, chunks)
    verdict = judge(question, chunks, answer)
    return {
        "question": question,
        "chunks": chunks,
        "answer": answer,
        "judge": verdict,
    }


if __name__ == "__main__":
    res = answer_with_judge("What is gradient descent?")
    print("\n--- RASPUNS ---\n", res["answer"])
    print("\n--- JUDGE ---\n", res["judge"])
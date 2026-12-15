"""gui.py - fereastra de chat (Gradio) pentru asistentul RAG, cu statusul fiecarui pas.

Rulare (din lab6):  python -m app.gui        -> se deschide singur in browser, la http://127.0.0.1:7860
Optiuni:  --no-preload (nu incarca modelele la pornire)   --no-judge (sare peste LLM-as-a-Judge, mai rapid)
"""
import argparse
import base64
from pathlib import Path

import gradio as gr
import torch

from app.assistant import STEPS, User, ask_steps, warmup
from llm.finetune import BASE_LLM, LLM_FINETUNED_DIR
from llm.pipeline import JUDGE_LLM

# Doar simboluri Unicode care exista in Departure Mono. Bifa ✓ nu e in font (ar aparea in alt font),
# asa ca folosesc √, care arata aproape la fel. Langa simbol scriu si ce inseamna.
ICONS = {"pending": "□ waiting", "running": "► running", "ok": "√ done", "blocked": "× blocked", "skipped": "– skipped"}
# Fontul Departure Mono (licenta SIL OFL, in fonts/LICENSE). Il pun direct in CSS ca base64,
# asa merge si fara internet si nu trebuie configurat Gradio sa serveasca fisiere locale.
FONT = "Departure Mono"
FONT_FILE = Path(__file__).resolve().parent / "fonts" / "DepartureMono-Regular.woff2"


def font_css():
    data = base64.b64encode(FONT_FILE.read_bytes()).decode()
    return (f'@font-face {{ font-family: "{FONT}"; src: url(data:font/woff2;base64,{data}) format("woff2"); }}\n'
            f'* {{ font-family: "{FONT}", ui-monospace, monospace !important; }}\n'   # peste tot, si in chat si in tabele
            '.status-table td, .status-table th { word-break: normal; overflow-wrap: normal; }\n'   # nu rupe cuvintele
            '.status-table td:nth-child(-n+2), .status-table th:nth-child(-n+2) { white-space: nowrap; }')   # "√ done" pe un rand


EXAMPLES = [
    "What is gradient descent?",
    "How does a random forest reduce overfitting?",
    "What is the difference between PCA and k-means?",
    "What is the capital of France?",
]


def device_info():
    if torch.cuda.is_available():
        return f"GPU {torch.cuda.get_device_name(0)}"
    return "CPU (no GPU found, answers will be slow)"


def render_steps(steps, user):
    rows = ["| Status | Step | Details |", "|---|---|---|"]
    rows += [f"| {ICONS[state]} | {name} | {text} |" for name, (state, text) in steps.items()]
    rows.append(f"\nWarnings for this session: **{user.strikes}**")
    return "\n".join(rows)


def render_sources(res):
    if not res["chunks"]:
        return "*No sources for this answer.*"
    parts = []
    for i, c in enumerate(res["chunks"], 1):
        text = c["text"][:400] + ("..." if len(c["text"]) > 400 else "")
        info = f"score {c['score']:.2f}"
        if c.get("rerank") is not None:
            info += f", rerank {c['rerank']:.2f}"
        if c.get("course"):
            info += ", course slides"
        parts.append(f"**[{i}] {c['source']}, p. {c['page']}** ({info})\n\n> {text}")
    return "\n\n".join(parts)

def render_judge(res):
    v = res["judge"]
    if v is None:
        return "*The judge did not run for this message.*"
    badge = "√ passed" if v["passed"] else "× not passed"
    return (f"**{badge}**\n\n| Correctness | Completeness | Faithfulness |\n|---|---|---|\n"
            f"| {v['correctness']}/5 | {v['completeness']}/5 | {v['faithfulness']}/5 |\n\n{v['reason']}")


def build_app(use_judge=True):
    adapter = "with LoRA adapter" if (LLM_FINETUNED_DIR / "adapter_config.json").exists() else "WITHOUT fine-tuning"
    with gr.Blocks(title="ML Course Assistant") as demo:
        gr.Markdown(f"# ML Course Assistant (mini RAG)\n"
                    f"Answers questions from the course books. Generator: `{BASE_LLM}` ({adapter}) · "
                    f"judge and guardrails: `{JUDGE_LLM}` · {device_info()}")
        user = gr.State(User)          # fiecare tab din browser primeste utilizatorul lui
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(height=520, label="Chat")
                msg = gr.Textbox(placeholder="Ask something about Machine Learning...", show_label=False)
                with gr.Row():
                    send = gr.Button("Send", variant="primary")
                    clear = gr.Button("Clear chat")
                gr.Examples(EXAMPLES, inputs=msg)
            with gr.Column(scale=2):
                status = gr.Markdown(render_steps({s: ("pending", "") for s in STEPS}, User()), label="Status",
                                     elem_classes="status-table")
                with gr.Accordion("LLM-as-a-Judge", open=True):
                    judge_box = gr.Markdown("*No answer yet.*")
                with gr.Accordion("Retrieved sources", open=False):
                    sources = gr.Markdown("*No answer yet.*")

        def respond(message, history, user):
            message = (message or "").strip()
            if not message:
                yield "", history, gr.skip(), gr.skip(), gr.skip(), user
                return
            history = (history or []) + [{"role": "user", "content": message}]
            steps = {s: ("pending", "") for s in STEPS}
            res = None
            for kind, data in ask_steps(message, user, use_judge=use_judge):
                if kind == "status":
                    steps[data["step"]] = (data["state"], data["text"])
                    yield "", history, render_steps(steps, user), gr.skip(), gr.skip(), user
                else:
                    res = data
            history = history + [{"role": "assistant", "content": res["answer"]}]
            yield "", history, render_steps(steps, user), render_judge(res), render_sources(res), user

        outputs = [msg, chat, status, judge_box, sources, user]
        msg.submit(respond, [msg, chat, user], outputs)
        send.click(respond, [msg, chat, user], outputs)
        clear.click(lambda: ([], "*No answer yet.*", "*No answer yet.*"), None, [chat, judge_box, sources])
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-preload", action="store_true")
    parser.add_argument("--no-judge", action="store_true")
    args = parser.parse_args()
    if not args.no_preload:
        warmup()       # judge-ul se incarca oricum, pentru ca il folosesc si la guardrails
    demo = build_app(use_judge=not args.no_judge)
    theme = gr.themes.Soft(font=[FONT, "ui-monospace", "monospace"], font_mono=[FONT, "ui-monospace", "monospace"])
    demo.queue(default_concurrency_limit=1).launch(inbrowser=True, theme=theme, css=font_css())   # o intrebare pe rand pe placa video


if __name__ == "__main__":
    main()
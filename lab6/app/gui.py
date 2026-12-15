"""gui.py - fereastra de chat (Gradio) pentru asistentul RAG, cu statusul fiecarui pas.

Rulare (din lab6):  python -m app.gui        -> se deschide singur in browser, la http://127.0.0.1:7860
Optiuni:  --no-preload (nu incarca modelele la pornire)   --no-judge (sare peste LLM-as-a-Judge, mai rapid)
          --share (link public, valabil 72 de ore)   --lan (se poate deschide si de pe laptop, prin Tailscale)
"""
import argparse
import base64
from pathlib import Path

import gradio as gr
import torch

from app.assistant import STEPS, User, ask_steps, warmup
from llm.finetune import BASE_LLM, LLM_FINETUNED_DIR
from llm.pipeline import JUDGE_LLM
from rag.retrieval import RERANKER

# Doar simboluri Unicode care exista in Departure Mono. Bifa ✓ nu e in font (ar aparea in alt font),
# asa ca folosesc √, care arata aproape la fel. Langa simbol scriu si ce inseamna.
ICONS = {"pending": "□ waiting", "running": "► running", "ok": "√ done", "blocked": "× blocked", "skipped": "– skipped"}
# Fontul Departure Mono (licenta SIL OFL, in fonts/LICENSE). Il pun direct in CSS ca base64,
# asa merge si fara internet si nu trebuie configurat Gradio sa serveasca fisiere locale.
FONT = "Departure Mono"
FONT_FILE = Path(__file__).resolve().parent / "fonts" / "DepartureMono-Regular.woff2"
# Culorile (tonuri calde de pamant). Le folosesc si in tema Gradio, si in CSS pentru text.
C = {"deep_brown": "#2A1710", "rust": "#A55A47", "olive_green": "#5E593B", "mustard": "#C89633",
     "burnt_orange": "#A13D19", "camel": "#A87D5B", "warm_beige": "#A1927B", "taupe": "#8E7E71",
     "chocolate": "#573A2A", "olive": "#43431F", "moss": "#595E36", "forest": "#3E4033",
     "deep_gold": "#C6973F", "bronze": "#7A4227", "terracotta": "#A04F34", "brick": "#8B2928"}
# culoarea fiecarui status din tabel
STATE_COLORS = {"pending": "taupe", "running": "burnt_orange", "ok": "moss", "blocked": "brick", "skipped": "warm_beige"}


def tint(color, t):
    """Amesteca o culoare cu alb (t > 0, mai deschisa) sau cu negru (t < 0, mai inchisa)."""
    rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    to = 255 if t > 0 else 0
    return "#" + "".join(f"{round(c + (to - c) * abs(t)):02x}" for c in rgb)


def shades(color, name):
    """Gradio vrea 11 nuante pentru fiecare culoare a temei (50 = foarte deschis, 950 = foarte inchis).
    Culoarea mea e la 500, restul le fac amestecand-o cu alb sau cu negru."""
    steps = {50: .92, 100: .84, 200: .68, 300: .5, 400: .25, 500: 0,
             600: -.15, 700: -.3, 800: -.45, 900: -.6, 950: -.72}
    return gr.themes.Color(**{f"c{k}": tint(color, t) if t else color for k, t in steps.items()}, name=name)


PAPER = tint(C["mustard"], .9)           # fundalul paginii, crem
CARD = tint(C["mustard"], .95)            # fundalul blocurilor
LINE = tint(C["warm_beige"], .6)         # marginile


def font_css():
    data = base64.b64encode(FONT_FILE.read_bytes()).decode()
    states = "\n".join(f".st-{s} {{ color: {C[c]} !important; font-weight: bold; }}" for s, c in STATE_COLORS.items())
    return (f'@font-face {{ font-family: "{FONT}"; src: url(data:font/woff2;base64,{data}) format("woff2"); }}\n'
            f'* {{ font-family: "{FONT}", ui-monospace, monospace !important; }}\n'   # peste tot, si in chat si in tabele
            '.status-table td, .status-table th { word-break: normal; overflow-wrap: normal; }\n'   # nu rupe cuvintele
            '.status-table td:nth-child(-n+2), .status-table th:nth-child(-n+2) { white-space: nowrap; }\n'   # "√ done" pe un rand
            f'h1 {{ color: {C["burnt_orange"]} !important; }}\n'
            # numele modelelor din header (si orice `code`): text verde (Moss) pe verde foarte deschis
            f'code {{ color: {C["moss"]} !important; background: {tint(C["moss"], .85)} !important; '
            f'border-color: {tint(C["moss"], .6)} !important; font-weight: bold; }}\n'
            f'th {{ background: {C["chocolate"]} !important; color: {PAPER} !important; }}\n'
            f'td {{ color: {C["deep_brown"]}; }}\n'
            f'.status-table td:nth-child(2) {{ color: {C["chocolate"]} !important; font-weight: bold; }}\n'
            f'.status-table td:nth-child(3) {{ color: {C["olive_green"]} !important; }}\n'
            f'{states}\n'
            f'.strikes {{ color: {C["brick"]} !important; font-weight: bold; }}\n'
            f'.no-strikes {{ color: {C["moss"]} !important; font-weight: bold; }}\n'
            f'.score-high {{ color: {C["moss"]} !important; font-weight: bold; }}\n'
            f'.score-mid {{ color: {C["deep_gold"]} !important; font-weight: bold; }}\n'
            f'.score-low {{ color: {C["brick"]} !important; font-weight: bold; }}\n'
            f'.src-title {{ color: {C["rust"]} !important; font-weight: bold; }}\n'
            f'.src-course {{ color: {C["olive_green"]} !important; font-weight: bold; }}\n'
            f'blockquote {{ border-left: 3px solid {C["camel"]} !important; color: {C["chocolate"]} !important; }}\n'
            # mesajul trimis de utilizator in chat: verde (Moss) cu text crem
            f'.message.user {{ background: {C["moss"]} !important; border-color: {C["olive"]} !important; }}\n'
            f'.message.user * {{ color: {PAPER} !important; }}')


# tema se schimba singura pe dark mode daca browserul e pe dark; culorile mele sunt facute pentru fundal deschis
FORCE_LIGHT = ("<script>const u = new URL(location); if (u.searchParams.get('__theme') !== 'light') "
               "{ u.searchParams.set('__theme', 'light'); location.replace(u); }</script>")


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
    rows += [f'| <span class="st-{state}">{ICONS[state]}</span> | {name} | {text} |' for name, (state, text) in steps.items()]
    cls = "strikes" if user.strikes else "no-strikes"
    rows.append(f'\nWarnings for this session: <span class="{cls}">{user.strikes}</span>')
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
            info += ', <span class="src-course">course slides</span>'
        parts.append(f'<span class="src-title">[{i}] {c["source"]}, p. {c["page"]}</span> ({info})\n\n> {text}')
    return "\n\n".join(parts)


def render_judge(res):
    v = res["judge"]
    if v is None:
        return "*The judge did not run for this message.*"
    badge = '<span class="st-ok">√ passed</span>' if v["passed"] else '<span class="st-blocked">× not passed</span>'

    def score(x):
        cls = "score-high" if x >= 4 else ("score-mid" if x == 3 else "score-low")
        return f'<span class="{cls}">{x}/5</span>'

    return (f"{badge}\n\n| Correctness | Completeness | Faithfulness |\n|---|---|---|\n"
            f"| {score(v['correctness'])} | {score(v['completeness'])} | {score(v['faithfulness'])} |\n\n{v['reason']}")


def build_app(use_judge=True):
    adapter = "with LoRA adapter" if (LLM_FINETUNED_DIR / "adapter_config.json").exists() else "WITHOUT fine-tuning"
    with gr.Blocks(title="ML Course Assistant") as demo:
        gr.Markdown(f"# ML Course Assistant (mini RAG)\n"
                    f"Answers questions from the course books and slides (V1–V10), in English, German or Romanian. "
                    f"Generator: `{BASE_LLM}` ({adapter}) · judge and guardrails: `{JUDGE_LLM}` · "
                    f"retrieval: fine-tuned `multilingual-e5-small` + `{RERANKER}` · {device_info()}")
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
    parser.add_argument("--share", action="store_true", help="link public *.gradio.live, valabil 72 de ore")
    parser.add_argument("--lan", action="store_true", help="accepta conexiuni de pe alte dispozitive (Tailscale, Wi-Fi)")
    args = parser.parse_args()
    if not args.no_preload:
        warmup()       # judge-ul se incarca oricum, pentru ca il folosesc si la guardrails
    demo = build_app(use_judge=not args.no_judge)
    theme = gr.themes.Soft(primary_hue=shades(C["mustard"], "mustard"), secondary_hue=shades(C["rust"], "rust"),
                           neutral_hue=shades(C["taupe"], "taupe"),
                           font=[FONT, "ui-monospace", "monospace"], font_mono=[FONT, "ui-monospace", "monospace"])
    theme = theme.set(
        body_background_fill=PAPER, body_text_color=C["deep_brown"], body_text_color_subdued=C["taupe"],
        background_fill_primary=CARD, background_fill_secondary=PAPER,
        block_background_fill=CARD, block_border_color=LINE, border_color_primary=LINE,
        block_label_background_fill=tint(C["camel"], .75), block_label_text_color=C["chocolate"],
        block_title_text_color=C["chocolate"], accordion_text_color=C["chocolate"],
        color_accent=C["burnt_orange"], color_accent_soft=tint(C["camel"], .75), link_text_color=C["rust"],
        # Send: mustar cu text maro inchis; Clear chat: bej cu text ciocolatiu
        button_primary_background_fill=C["mustard"], button_primary_background_fill_hover=C["deep_gold"],
        button_primary_text_color=C["deep_brown"], button_primary_text_color_hover=C["deep_brown"],
        button_primary_border_color=C["bronze"],
        button_secondary_background_fill=tint(C["camel"], .75),
        button_secondary_background_fill_hover=tint(C["camel"], .6),
        button_secondary_text_color=C["chocolate"], button_secondary_border_color=C["taupe"],
        input_background_fill="#FFFDF9", input_border_color=LINE, input_border_color_focus=C["camel"],
        input_placeholder_color=C["warm_beige"],
        table_border_color=LINE, table_even_background_fill=CARD, table_odd_background_fill=PAPER,
    )
    demo.queue(default_concurrency_limit=1).launch(   # o intrebare pe rand pe placa video
        inbrowser=True, share=args.share, server_name="0.0.0.0" if args.lan else None, theme=theme, css=font_css(), head=FORCE_LIGHT)


if __name__ == "__main__":
    main()
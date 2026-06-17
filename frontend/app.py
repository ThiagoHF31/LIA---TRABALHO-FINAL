"""
Frontend Streamlit — Agente RAG ANEEL (Ceinha).

Premium UI com:
- Splash screen animada
- Refinamento de pergunta via Ollama (gemma4 local)
- Resposta via Groq (llama-3.1-8b-instant)
- Histórico de conversa (5 turnos)
- Fontes agrupadas por documento
- Glassmorphism + animações neurais
"""
# pyrefly: ignore [missing-import]
from __future__ import annotations

import base64
import html
import re
import sys
import time
from pathlib import Path
from textwrap import dedent

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


_STYLE_BLOCK_RE = re.compile(r"<style>(.*?)</style>", re.DOTALL | re.IGNORECASE)


def _compress_style(match: re.Match) -> str:
    """Comprime o conteúdo de <style>...</style> em uma única linha.

    CommonMark/markdown-it terminam um bloco HTML quando encontram linha em
    branco. Se há \\n\\n dentro de <style>, o resto do CSS é renderizado como
    parágrafo (CSS vaza como texto). Comprimir resolve definitivamente.
    """
    css = match.group(1)
    # Remove comentários CSS, colapsa whitespace
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    css = re.sub(r"\s+", " ", css).strip()
    return f"<style>{css}</style>"


def _inject(markup: str) -> None:
    """Injeta HTML/CSS evitando que o markdown-it trate indentação ou linhas em
    branco como gatilho de bloco de código / fim de bloco HTML."""
    txt = dedent(markup).strip()
    txt = _STYLE_BLOCK_RE.sub(_compress_style, txt)
    st.markdown(txt, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# 1) CONFIG DA PÁGINA
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CEIA · Agente RAG ANEEL · LIA",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ──────────────────────────────────────────────────────────────────────────────
# Saneamento de nomes de arquivo (mojibake CP850 / Windows-1252)
# ──────────────────────────────────────────────────────────────────────────────
_MOJIBAKE_FIX = {
    "╞": "ã",   # Adesão, Medição
    "Σ": "õ",   # Contribuições
    "Γ": "ç",   # raro
    "Φ": "é",   # raro
    "ú": "ú",
}


def _clean_filename(name: str, max_len: int = 48) -> str:
    """Conserta mojibake comum em filenames vindos da indexação antiga."""
    if not name:
        return "arquivo"
    fixed = "".join(_MOJIBAKE_FIX.get(c, c) for c in name)
    # Remove caracteres de controle / não-imprimíveis
    fixed = "".join(c for c in fixed if c.isprintable())
    if len(fixed) > max_len:
        # Mantém início + extensão
        stem, dot, ext = fixed.rpartition(".")
        if dot:
            keep = max_len - len(ext) - 2
            fixed = stem[: max(keep, 8)] + "…." + ext
        else:
            fixed = fixed[: max_len - 1] + "…"
    return fixed


# ──────────────────────────────────────────────────────────────────────────────
# 2) CACHE DE RECURSOS RAG  (instancia tudo UMA vez)
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_rag_resources():
    from src.question_rag.fazer_melhorar_perguntas import (
        carregar_banco,
        criar_chain_chat,
        criar_llm,
        criar_llm_refinador,
        criar_retriever,
    )

    banco = carregar_banco()
    llm = criar_llm()
    refinador = criar_llm_refinador()
    retriever = criar_retriever(banco)
    chain_chat = criar_chain_chat(llm)
    return {
        "banco": banco,
        "llm": llm,
        "refinador": refinador,
        "retriever": retriever,
        "chain_chat": chain_chat,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 3) CSS GLOBAL (sempre presente)
# ──────────────────────────────────────────────────────────────────────────────
_inject("""
<style>
header, [data-testid="stHeader"], .stDeployButton,
[data-testid="stStatusWidget"], [data-testid="stToolbar"] { display: none !important; }
footer { visibility: hidden !important; }
.main .block-container { padding: 0 !important; margin: 0 !important; }
.stApp { background-color: #050B1A !important; }
</style>
""")

# ──────────────────────────────────────────────────────────────────────────────
# 4) SPLASH SCREEN — só carrega 1x por sessão e aguarda o cache aquecer
# ──────────────────────────────────────────────────────────────────────────────
if "splash_done" not in st.session_state:
    st.session_state.splash_done = False

if not st.session_state.splash_done:
    splash_file = ROOT / "frontend" / "loading-screen (2).html"
    try:
        splash_html = splash_file.read_text(encoding="utf-8")
        splash_b64 = base64.b64encode(splash_html.encode("utf-8")).decode()
        import streamlit.components.v1 as components
        components.iframe(f"data:text/html;base64,{splash_b64}", height=800, scrolling=False)
    except Exception:
        _inject("""
        <h1 style='color:#00D2FF;text-align:center;margin-top:30vh;font-family:Inter,sans-serif;'>
            Aquecendo a Ceinha…
        </h1>
        """)

    t0 = time.time()
    _ = get_rag_resources()
    aquecido_em = time.time() - t0
    # Garante pelo menos 3s de splash para a animação respirar, sem ser cansativo
    restante = max(0.0, 3.0 - aquecido_em)
    if restante:
        time.sleep(restante)

    st.session_state.splash_done = True
    st.rerun()

# ──────────────────────────────────────────────────────────────────────────────
# 5) CSS PREMIUM (pós-splash)
# ──────────────────────────────────────────────────────────────────────────────
_inject("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root {
    --bg-deep:        #050B1A;
    --bg-panel:       rgba(15, 26, 50, 0.72);
    --bg-panel-soft:  rgba(15, 26, 50, 0.45);
    --accent:         #00D2FF;
    --accent-soft:    #38BDF8;
    --accent-glow:    rgba(0, 210, 255, 0.35);
    --text:           #F1F5F9;
    --text-dim:       #94A3B8;
    --user-grad-1:    #0EA5E9;
    --user-grad-2:    #2563EB;
    --ai-bg:          rgba(15, 23, 42, 0.85);
    --border-soft:    rgba(0, 210, 255, 0.25);
    --border-strong:  rgba(0, 210, 255, 0.55);
}

* { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important; }
code, pre { font-family: 'JetBrains Mono', monospace !important; }
/* Preservar fonte das Material Icons (chevrons, etc.) */
[data-testid="stIconMaterial"],
[data-testid="stIconMaterial"] *,
.material-icons,
.material-icons-outlined,
.material-icons-round,
.material-symbols-rounded,
.material-symbols-outlined {
    font-family: 'Material Symbols Rounded', 'Material Symbols Outlined', 'Material Icons' !important;
    font-feature-settings: 'liga' !important;
    -webkit-font-feature-settings: 'liga' !important;
}

.stApp { background: var(--bg-deep) !important; color: var(--text) !important; }

#neural-bg {
    position: fixed; inset: 0; z-index: -1; overflow: hidden;
    pointer-events: none;
}
#neural-bg::after {
    content: ""; position: absolute; inset: 0;
    background: radial-gradient(ellipse at top, rgba(0,210,255,0.10) 0%, transparent 55%),
                radial-gradient(ellipse at bottom, rgba(37,99,235,0.10) 0%, transparent 60%);
}

.block-container { padding: 1.5rem 3rem 2rem 3rem !important; max-width: 1400px; }

.hero {
    display: flex; align-items: center; gap: 28px;
    padding: 18px 28px;
    background: var(--bg-panel);
    border: 1px solid var(--border-soft);
    border-radius: 20px;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    box-shadow: 0 10px 40px rgba(0,0,0,0.45), 0 0 30px rgba(0,210,255,0.10) inset;
    margin-bottom: 22px;
}
.ceinha-avatar {
    width: 140px; height: 140px; border-radius: 50%;
    border: 3px solid var(--accent); overflow: hidden;
    background: #000; flex-shrink: 0; position: relative;
    box-shadow: 0 0 40px var(--accent-glow), 0 0 0 6px rgba(0,210,255,0.06);
    animation: pulseGlow 4s ease-in-out infinite;
}
@keyframes pulseGlow {
    0%, 100% { box-shadow: 0 0 30px var(--accent-glow), 0 0 0 6px rgba(0,210,255,0.06); }
    50%      { box-shadow: 0 0 55px var(--accent-glow), 0 0 0 10px rgba(0,210,255,0.10); }
}
.ceinha-iframe {
    position: absolute; top: 50%; left: 50%;
    width: 800px; height: 800px; border: 0;
    transform: translate(-50%, -50%) scale(0.245);
}
.hero-brand {
    display: flex; align-items: center; gap: 8px;
    margin-bottom: 8px;
}
.brand-chip {
    display: inline-flex; align-items: center;
    padding: 3px 12px; border-radius: 999px;
    font-size: 0.72rem; font-weight: 800; letter-spacing: 0.18em;
    text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace !important;
}
.brand-chip-ceia {
    background: rgba(0, 210, 255, 0.15);
    color: var(--accent);
    border: 1px solid rgba(0, 210, 255, 0.45);
}
.brand-chip-lia {
    background: rgba(139, 92, 246, 0.18);
    color: #C4B5FD;
    border: 1px solid rgba(139, 92, 246, 0.45);
}
.brand-sep { color: var(--text-dim); font-weight: 700; }
.hero-text h1 {
    margin: 0;
    font-size: 2.6rem; font-weight: 800; letter-spacing: -0.02em;
    background: linear-gradient(120deg, #FFFFFF 0%, #00D2FF 60%, #38BDF8 100%);
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent;
    text-shadow: 0 0 30px rgba(0,210,255,0.12);
}
.hero-text .tagline {
    color: var(--text-dim); font-size: 0.95rem; margin-top: 6px;
    display: flex; align-items: center; gap: 10px;
}
.status-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 3px 10px; border-radius: 999px;
    background: rgba(34, 197, 94, 0.12); color: #4ADE80;
    font-size: 0.78rem; font-weight: 600;
    border: 1px solid rgba(34, 197, 94, 0.35);
}
.status-pill::before {
    content: ""; width: 6px; height: 6px; border-radius: 50%;
    background: #4ADE80; box-shadow: 0 0 8px #4ADE80;
    animation: blink 1.6s ease-in-out infinite;
}
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.4} }

.panel {
    background: var(--bg-panel);
    border: 1px solid var(--border-soft);
    border-radius: 18px;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    box-shadow: 0 10px 40px rgba(0,0,0,0.40);
}
.panel-title {
    font-weight: 700; font-size: 0.78rem; letter-spacing: 0.14em;
    text-transform: uppercase; color: var(--accent);
    margin: 0 0 14px 0;
    display: flex; align-items: center; gap: 8px;
}

.chat-container {
    display: flex; flex-direction: column;
    gap: 10px; padding: 24px;
    height: 62vh; min-height: 480px;
    overflow-y: auto; scroll-behavior: smooth;
    border-radius: 18px;
    background: var(--bg-panel);
    border: 1px solid var(--border-soft);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    box-shadow: 0 10px 40px rgba(0,0,0,0.40), inset 0 0 60px rgba(0,210,255,0.04);
}
.chat-container::-webkit-scrollbar { width: 8px; }
.chat-container::-webkit-scrollbar-track { background: transparent; }
.chat-container::-webkit-scrollbar-thumb {
    background: rgba(0,210,255,0.25); border-radius: 4px;
}
.chat-container::-webkit-scrollbar-thumb:hover { background: rgba(0,210,255,0.45); }

.bubble {
    padding: 13px 18px; border-radius: 18px;
    max-width: 78%; font-size: 0.95rem; line-height: 1.55;
    white-space: pre-wrap; word-wrap: break-word;
    animation: slideIn 0.28s cubic-bezier(0.16, 1, 0.3, 1);
}
@keyframes slideIn {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}
.user-wrapper { display: flex; justify-content: flex-end; }
.ai-wrapper   { display: flex; justify-content: flex-start; }
.user-bubble {
    background: linear-gradient(135deg, var(--user-grad-1), var(--user-grad-2));
    color: #fff; border-bottom-right-radius: 4px;
    box-shadow: 0 8px 24px rgba(14,165,233,0.30);
}
.ai-bubble {
    background: var(--ai-bg);
    color: var(--text);
    border: 1px solid var(--border-soft);
    border-bottom-left-radius: 4px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.30);
}
.ai-bubble::before {
    content: "⚡ CEIA";
    display: block;
    font-size: 0.7rem; font-weight: 700; letter-spacing: 0.18em;
    color: var(--accent); margin-bottom: 6px; text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace !important;
}
.empty-state {
    text-align: center; color: var(--text-dim);
    margin: auto; padding: 40px 20px;
}
.empty-state .icon { font-size: 3rem; margin-bottom: 14px; opacity: 0.7; }
.empty-state h3 { color: var(--text); font-weight: 600; margin: 0 0 8px 0; }
.suggestion-chip {
    display: inline-block; padding: 8px 14px;
    margin: 4px; border-radius: 999px;
    background: rgba(0,210,255,0.08);
    border: 1px solid var(--border-soft);
    color: var(--accent); font-size: 0.85rem;
    cursor: default;
}

.stChatInputContainer,
[data-testid="stChatInputContainer"],
[data-testid="stBottomBlockContainer"],
[data-testid="stBottom"] { background: transparent !important; padding-bottom: 12px; }

[data-testid="stChatInput"],
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] > div > div {
    background: rgba(15, 26, 50, 0.92) !important;
    border-color: var(--border-strong) !important;
}
[data-testid="stChatInput"] {
    border: 2px solid var(--border-strong) !important;
    border-radius: 14px !important;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    box-shadow: 0 8px 30px rgba(0,210,255,0.18) !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
    overflow: hidden;
}
[data-testid="stChatInput"]:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 8px 40px rgba(0,210,255,0.45) !important;
}
/* Force transparency on baseweb internal wrappers (.st-ae / data-baseweb) */
[data-testid="stChatInput"] [data-baseweb],
[data-testid="stChatInput"] [class^="st-"]:not([class*="emotion-cache"]):not(button) {
    background: transparent !important;
    background-color: transparent !important;
}
[data-testid="stChatInput"] textarea,
[data-testid="stChatInputTextArea"] textarea {
    color: #FFFFFF !important;
    font-size: 1rem !important;
    caret-color: var(--accent) !important;
    background: transparent !important;
    background-color: transparent !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
[data-testid="stChatInput"] textarea::placeholder,
[data-testid="stChatInputTextArea"] textarea::placeholder {
    color: rgba(148, 163, 184, 0.85) !important;
    -webkit-text-fill-color: rgba(148, 163, 184, 0.85) !important;
}
[data-testid="stChatInput"] button {
    background: rgba(0, 210, 255, 0.18) !important;
    border: 1px solid rgba(0, 210, 255, 0.45) !important;
    border-radius: 10px !important;
    transition: all 0.2s ease;
}
[data-testid="stChatInput"] button:hover {
    background: rgba(0, 210, 255, 0.35) !important;
    box-shadow: 0 4px 14px rgba(0, 210, 255, 0.35);
}
[data-testid="stChatInput"] button svg,
[data-testid="stChatInput"] button path { fill: var(--accent) !important; color: var(--accent) !important; }

.stButton > button {
    background: linear-gradient(135deg, rgba(0,210,255,0.15), rgba(37,99,235,0.15)) !important;
    color: var(--accent) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 10px !important;
    padding: 8px 16px !important;
    font-weight: 600 !important; font-size: 0.85rem !important;
    transition: all 0.2s ease;
    backdrop-filter: blur(8px);
}
.stButton > button:hover {
    background: linear-gradient(135deg, rgba(0,210,255,0.30), rgba(37,99,235,0.30)) !important;
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(0,210,255,0.25) !important;
}

[data-testid="stExpander"] {
    background: var(--bg-panel-soft) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: 12px !important;
    backdrop-filter: blur(8px);
    margin-bottom: 8px !important;
    overflow: hidden;
}
[data-testid="stExpander"] summary {
    color: var(--text) !important;
    font-weight: 500 !important;
    padding: 12px 16px !important;
    font-size: 0.85rem !important;
    line-height: 1.4 !important;
    white-space: normal !important;
    word-break: break-word !important;
    border-radius: 12px !important;
}
[data-testid="stExpander"] summary:hover {
    color: var(--accent) !important;
    background: rgba(0, 210, 255, 0.05) !important;
}
[data-testid="stExpander"] summary p { margin: 0 !important; }
[data-testid="stExpander"] [data-testid="stExpanderDetails"] { padding: 12px 16px !important; }
[data-testid="stExpander"] p,
[data-testid="stExpander"] div,
[data-testid="stExpander"] span { color: var(--text) !important; }
[data-testid="stExpander"] .stCaption,
[data-testid="stExpander"] .stCaption p {
    color: var(--accent) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 500 !important; font-size: 0.72rem !important;
    letter-spacing: 0.05em;
    margin-bottom: 6px !important;
}

[data-testid="column"]:nth-child(2) * { color: var(--text) !important; }
.info-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 8px 14px; margin-bottom: 6px;
    background: var(--bg-panel-soft);
    border: 1px solid var(--border-soft);
    border-radius: 10px;
    font-size: 0.85rem;
}
.info-row .label { color: var(--text-dim); }
.info-row .value { color: var(--accent); font-weight: 600; font-family: 'JetBrains Mono', monospace; }
</style>
""")

# ──────────────────────────────────────────────────────────────────────────────
# 6) FUNDO ANIMADO + AVATAR
# ──────────────────────────────────────────────────────────────────────────────
def _embed_html_file(path: Path, transform=None) -> str:
    try:
        content = path.read_text(encoding="utf-8")
        if transform:
            content = transform(content)
        b64 = base64.b64encode(content.encode("utf-8")).decode()
        return f"data:text/html;base64,{b64}"
    except Exception:
        return ""


bg_src = _embed_html_file(ROOT / "frontend" / "neural-background.html")
if bg_src:
    _inject(f'<div id="neural-bg"><iframe src="{bg_src}" style="width:100%;height:100%;border:0;" scrolling="no"></iframe></div>')

ceinha_src = _embed_html_file(
    ROOT / "frontend" / "CEINHA.html",
    transform=lambda c: c.replace('<div class="brand">CEINHA</div>', "")
                         .replace("background: radial-gradient", "background: #000"),
)

# ──────────────────────────────────────────────────────────────────────────────
# 7) HERO
# ──────────────────────────────────────────────────────────────────────────────
rag = get_rag_resources()
total_chunks = 0
try:
    total_chunks = rag["banco"]._collection.count()
except Exception:
    pass

refinador_status = "Ollama gemma4 · ativo" if rag["refinador"] is not None else "Ollama offline · fallback"

_inject(f"""
<div class="hero">
    <div class="ceinha-avatar">
        <iframe src="{ceinha_src}" class="ceinha-iframe" scrolling="no"></iframe>
    </div>
    <div class="hero-text">
        <div class="hero-brand">
            <span class="brand-chip brand-chip-ceia">CEIA</span>
            <span class="brand-sep">·</span>
            <span class="brand-chip brand-chip-lia">LIA</span>
        </div>
        <h1>Agente RAG ANEEL</h1>
        <div class="tagline">
            <span class="status-pill">online</span>
            <span>Pesquisa semântica sobre {total_chunks:,} trechos de legislação do setor elétrico</span>
        </div>
    </div>
</div>
""")

# ──────────────────────────────────────────────────────────────────────────────
# 8) ESTADO DA SESSÃO
# ──────────────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_sources" not in st.session_state:
    st.session_state.last_sources = []
if "history_turns" not in st.session_state:
    st.session_state.history_turns = []
if "pending" not in st.session_state:
    st.session_state.pending = None

# ──────────────────────────────────────────────────────────────────────────────
# 9) LAYOUT PRINCIPAL
# ──────────────────────────────────────────────────────────────────────────────
col_chat, col_side = st.columns([3, 1], gap="medium")

with col_chat:
    chat_box = st.empty()

    def render_chat():
        if not st.session_state.messages:
            inner = (
                '<div class="empty-state">'
                '<div class="icon">⚡</div>'
                '<h3>Como posso ajudar?</h3>'
                '<p>Sou o agente RAG do CEIA · LIA, especialista em legislação ANEEL e mercado de energia elétrica brasileiro.</p>'
                '<div style="margin-top: 18px;">'
                '<span class="suggestion-chip">Como me cadastro como agente na CCEE?</span>'
                '<span class="suggestion-chip">Quais documentos são exigidos para modelagem de ativo?</span>'
                '<span class="suggestion-chip">Prazo para envio de relatórios à ANEEL?</span>'
                '</div></div>'
            )
        else:
            parts = []
            for msg in st.session_state.messages:
                txt = html.escape(msg["content"])
                if msg["role"] == "user":
                    parts.append(f'<div class="user-wrapper"><div class="bubble user-bubble">{txt}</div></div>')
                else:
                    parts.append(f'<div class="ai-wrapper"><div class="bubble ai-bubble">{txt}</div></div>')
            inner = "".join(parts)
        chat_box.markdown(
            f'<div class="chat-container" id="chat-container">{inner}</div>',
            unsafe_allow_html=True,
        )

    render_chat()

    if prompt := st.chat_input("Pergunte sobre regulação ANEEL…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.pending = prompt
        st.rerun()

# ──────────────────────────────────────────────────────────────────────────────
# 10) SIDE PANEL — FONTES + INFO
# ──────────────────────────────────────────────────────────────────────────────
with col_side:
    _inject(f"""
    <div class="panel" style="padding: 16px 18px; margin-bottom: 14px;">
        <div class="panel-title">📊 Sistema</div>
        <div class="info-row"><span class="label">Trechos indexados</span><span class="value">{total_chunks:,}</span></div>
        <div class="info-row"><span class="label">Refinamento</span><span class="value" style="font-size:0.78rem;">{refinador_status}</span></div>
        <div class="info-row"><span class="label">LLM resposta</span><span class="value" style="font-size:0.78rem;">Groq · llama-3.1-8b</span></div>
    </div>
    """)

    _inject('<div class="panel-title">Fontes desta resposta</div>')

    if st.session_state.last_sources:
        agrupado: dict[str, list] = {}
        for doc in st.session_state.last_sources:
            nome = doc.metadata.get("file_name", "Desconhecido")
            agrupado.setdefault(nome, []).append(doc)

        for nome, docs in agrupado.items():
            limpo = _clean_filename(nome)
            label = f"{limpo}   ·   {len(docs)} trecho(s)"
            with st.expander(label):
                for j, doc in enumerate(docs, start=1):
                    st.caption(f"Trecho {j}  ·  cosine ≥ 0.65")
                    st.write(doc.page_content)

        _inject("<br>")
        if st.button("Limpar conversa", use_container_width=True):
            st.session_state.messages = []
            st.session_state.last_sources = []
            st.session_state.history_turns = []
            st.rerun()
    else:
        _inject(
            '<p style="color: var(--text-dim); font-size: 0.9rem; padding: 10px 4px;">'
            'As fontes consultadas aparecerão aqui após cada resposta.</p>'
        )

# ──────────────────────────────────────────────────────────────────────────────
# 11) PROCESSAMENTO DA PERGUNTA PENDENTE
# ──────────────────────────────────────────────────────────────────────────────
if st.session_state.pending:
    pergunta_raw = st.session_state.pending
    st.session_state.pending = None

    from src.question_rag.fazer_melhorar_perguntas import (
        formatar_contexto,
        formatar_historico,
        recuperar_documentos,
        refinar_pergunta,
    )

    with st.spinner("Consultando documentos…"):
        try:
            pergunta = refinar_pergunta(rag["refinador"], pergunta_raw)
            docs = recuperar_documentos(rag["retriever"], pergunta)
            st.session_state.last_sources = docs

            if not docs:
                resposta = (
                    "Não encontrei documentos relevantes para essa pergunta. "
                    "Tente reformular com termos mais técnicos do setor elétrico."
                )
            else:
                historico_bloco = formatar_historico(st.session_state.history_turns, max_turnos=5)
                resposta = rag["chain_chat"].invoke({
                    "historico_bloco": historico_bloco,
                    "contexto"       : formatar_contexto(docs),
                    "pergunta"       : pergunta,
                })

            st.session_state.messages.append({"role": "assistant", "content": resposta})
            st.session_state.history_turns.append({"pergunta": pergunta_raw, "resposta": resposta})

        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "rate_limit" in error_msg.lower():
                msg = "⚠️ Limite de requisições do Groq atingido. Aguarde ~10s e tente novamente."
            else:
                msg = f"⚠️ Erro ao processar a pergunta: {error_msg[:200]}"
            st.session_state.messages.append({"role": "assistant", "content": msg})

    st.rerun()

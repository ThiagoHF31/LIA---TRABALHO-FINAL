"""
fazer_melhorar_perguntas.py — Módulo central do pipeline RAG.

Carregamento do banco vetorial, retriever, chains de resposta e refinamento
de pergunta via Ollama (gemma4) local. Importado pelo chat CLI e pelo frontend.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

# ── Configurações ─────────────────────────────────────────────────────────────
ROOT              = Path(__file__).resolve().parent.parent.parent
VECTOR_STORE_PATH = str(ROOT / "data" / "vector_store")

MODELO_EMBED    = "intfloat/multilingual-e5-small"
COLLECTION_NAME = "embeddings_salvar"
MODELO_LLM      = "llama-3.1-8b-instant"

# Docs relevantes para perguntas sobre ANEEL ficam acima de 0.85.
# 0.65 elimina ruído (footnotes, cabeçalhos) sem descartar docs legítimos.
SCORE_THRESHOLD = 0.65
K_DOCS          = 5

# Ollama local (Apple Silicon: usa Metal automaticamente)
OLLAMA_BASE_URL     = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_REFINE_MODEL = os.getenv("OLLAMA_REFINE_MODEL", "gemma4:latest")


# ── Device detection (Apple Silicon / CUDA / CPU) ─────────────────────────────
def _detectar_device() -> str:
    """Mac M-series → mps · NVIDIA → cuda · resto → cpu."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


EMBED_DEVICE = _detectar_device()


# ── Embedding com prefixos corretos para e5 ───────────────────────────────────
class E5Embeddings(HuggingFaceEmbeddings):
    """
    O modelo intfloat/multilingual-e5 exige prefixos diferentes para documentos e queries:
      - Documentos indexados: 'passage: {texto}'  (feito em aplicacao_ocr.py)
      - Queries de busca:     'query: {texto}'    (feito aqui em embed_query)

    Sem esse prefixo, query e documentos ficam em regiões diferentes do espaço
    vetorial e a busca por similaridade retorna resultados incorretos.
    """

    def embed_query(self, text: str) -> list[float]:
        return super().embed_documents([f"query: {text}"])[0]


# ── Funções públicas ──────────────────────────────────────────────────────────
def carregar_banco() -> Chroma:
    modelo_embedding = E5Embeddings(
        model_name=MODELO_EMBED,
        model_kwargs={"device": EMBED_DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=VECTOR_STORE_PATH,
        embedding_function=modelo_embedding,
    )


def criar_llm() -> ChatGroq:
    return ChatGroq(
        model=MODELO_LLM,
        temperature=0.1,
        max_tokens=2048,
    )


def criar_llm_refinador():
    """LLM local (Ollama gemma4) usado apenas para refinar perguntas — não vaza para Groq."""
    try:
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=OLLAMA_REFINE_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.0,
            num_predict=120,
        )
    except Exception:
        return None


def criar_retriever(banco: Chroma):
    """
    Busca direta por similaridade cosine. O modelo e5 com prefixo 'query:' já é
    otimizado para perguntas em linguagem natural — não precisamos de re-phrasing
    via LLM para keywords (testado: degrada o retrieval em footnotes/rodapés).
    O refinamento via Ollama é leve (gramática/clareza) e mantém a frase natural.
    """
    return banco.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": K_DOCS, "score_threshold": SCORE_THRESHOLD},
    )


_BASE_SYSTEM = """Você é um especialista em regulação da ANEEL, CCEE e do mercado de energia elétrica brasileiro.

Regras de resposta:
1. Use o contexto fornecido como sua principal fonte. Se ele tiver informação RELACIONADA à pergunta (mesmo que não responda 100% diretamente), USE essa informação e construa a melhor resposta possível.
2. NÃO comece com frases como "Não encontrei uma resposta direta" ou "No entanto, posso fornecer". Vá direto ao ponto.
3. Só responda exatamente "Não encontrei essa informação nos documentos disponíveis." quando o contexto não tiver NADA relacionado à pergunta.
4. Use linguagem clara e técnica, mantendo termos do setor elétrico quando apropriados (resolução, despacho, agente, CCEE, distribuidora, etc.).
5. Quando útil, cite o documento de origem entre parênteses ao final da informação."""


def criar_chain_resposta(llm):
    """Resposta one-shot (sem histórico)."""
    prompt = PromptTemplate(
        input_variables=["contexto", "pergunta"],
        template=_BASE_SYSTEM + """

Contexto dos documentos:
{contexto}

Pergunta: {pergunta}

Resposta:""",
    )
    return prompt | llm | StrOutputParser()


def criar_chain_chat(llm):
    """Resposta com histórico de conversa (para perguntas de acompanhamento)."""
    prompt = PromptTemplate(
        input_variables=["historico_bloco", "contexto", "pergunta"],
        template=_BASE_SYSTEM + """

{historico_bloco}Contexto dos documentos:
{contexto}

Pergunta atual: {pergunta}

Resposta:""",
    )
    return prompt | llm | StrOutputParser()


_REFINE_PROMPT = PromptTemplate(
    input_variables=["pergunta"],
    template="""Sua tarefa é reformular a pergunta abaixo para uma busca semântica em documentos da ANEEL.

Regras:
- Mantenha a INTENÇÃO ORIGINAL da pergunta.
- Use português formal e termos técnicos do setor elétrico quando ajudar (resolução, despacho, agente, CCEE, distribuidora, etc.).
- NÃO invente informação que não estava na pergunta.
- Retorne APENAS a pergunta reformulada, em UMA frase, sem aspas, sem explicação.

Pergunta original: {pergunta}

Pergunta reformulada:""",
)


def refinar_pergunta(llm_refinador, pergunta: str) -> str:
    """
    Refina a pergunta usando Ollama local (gemma4). Se o Ollama não estiver
    disponível, retorna a pergunta original — refinar via Groq aqui custaria
    requisição extra (rate-limit) e o ganho é marginal.
    """
    if llm_refinador is None or not pergunta.strip():
        return pergunta
    try:
        chain = _REFINE_PROMPT | llm_refinador | StrOutputParser()
        out = chain.invoke({"pergunta": pergunta}).strip()
        # Higieniza saída — gemma às vezes adiciona "Pergunta reformulada:" prefixo
        for prefix in ("Pergunta reformulada:", "Reformulada:", "Resposta:"):
            if out.lower().startswith(prefix.lower()):
                out = out[len(prefix):].strip()
        out = out.strip('"').strip("'").strip()
        # Sanidade: se vier vazio ou absurdamente longo, descarta
        if not out or len(out) > 4 * max(len(pergunta), 80):
            return pergunta
        return out
    except Exception:
        return pergunta


def recuperar_documentos(retriever, pergunta: str) -> list:
    return retriever.invoke(pergunta)


# llama-3.1-8b-instant tem context window de 8192 tokens.
# Reservamos ~2k para prompt+resposta, ~1k para histórico → ~5k para contexto.
# Em caracteres (≈ 4 chars/token PT): ~20.000 chars de contexto.
MAX_CTX_CHARS = 18000


def formatar_contexto(documentos: list, max_chars: int = MAX_CTX_CHARS) -> str:
    """Formata documentos como contexto, truncando se exceder o limite seguro."""
    partes = []
    total = 0
    for i, doc in enumerate(documentos):
        fonte = doc.metadata.get("file_name", "Desconhecido")
        bloco = f"[Documento {i+1} — {fonte}]\n{doc.page_content}"
        if total + len(bloco) > max_chars and partes:
            # Não cabe mais — para de adicionar (mantém pelo menos 1 doc)
            break
        partes.append(bloco)
        total += len(bloco) + 6  # +6 por "\n\n---\n\n"
    return "\n\n---\n\n".join(partes)


MAX_HIST_CHARS = 2500  # ~600 tokens para histórico


def formatar_historico(historico: list, max_turnos: int = 5, max_chars: int = MAX_HIST_CHARS) -> str:
    """Formata os últimos turnos de conversa, truncando respostas longas."""
    if not historico:
        return ""
    recentes = historico[-max_turnos:]
    linhas = []
    for turno in recentes:
        resp = turno["resposta"]
        # Trunca respostas longas no histórico (mantém só os primeiros 300 chars)
        if len(resp) > 300:
            resp = resp[:300].rsplit(" ", 1)[0] + "…"
        linhas.append(f"Usuário: {turno['pergunta']}")
        linhas.append(f"Assistente: {resp}")
    texto = "Histórico da conversa:\n" + "\n".join(linhas) + "\n\n"
    if len(texto) > max_chars:
        # corta do início (turnos mais antigos) mantendo no mínimo o último turno
        while len(texto) > max_chars and len(recentes) > 1:
            recentes = recentes[1:]
            linhas = []
            for turno in recentes:
                resp = turno["resposta"][:300]
                if len(turno["resposta"]) > 300:
                    resp = resp.rsplit(" ", 1)[0] + "…"
                linhas.append(f"Usuário: {turno['pergunta']}")
                linhas.append(f"Assistente: {resp}")
            texto = "Histórico da conversa:\n" + "\n".join(linhas) + "\n\n"
    return texto


# ── Teste rápido ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"[device] embeddings → {EMBED_DEVICE}")
    banco = carregar_banco()
    print(f"Total de documentos no banco: {banco._collection.count()}")

    llm        = criar_llm()
    refinador  = criar_llm_refinador()
    retriever  = criar_retriever(banco)
    chain      = criar_chain_resposta(llm)

    pergunta_raw = "como me cadastro como agente na ccee?"
    pergunta = refinar_pergunta(refinador, pergunta_raw)
    print(f"Pergunta refinada: {pergunta}")

    docs = recuperar_documentos(retriever, pergunta)
    print(f"Documentos recuperados: {len(docs)}")

    if not docs:
        print(f"Nenhum documento passou o filtro (score < {SCORE_THRESHOLD}).")
    else:
        contexto = formatar_contexto(docs)
        resposta = chain.invoke({"contexto": contexto, "pergunta": pergunta})
        print("\n=== RESPOSTA ===")
        print(resposta)

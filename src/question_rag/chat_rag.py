"""
chat_rag.py — Interface de chat interativo com RAG sobre documentos ANEEL.

Mantém histórico de conversa e mostra as fontes usadas em cada resposta.
Refinamento de pergunta via Ollama gemma4 local (opcional).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fazer_melhorar_perguntas import (
    EMBED_DEVICE,
    MODELO_LLM,
    OLLAMA_REFINE_MODEL,
    carregar_banco,
    criar_chain_chat,
    criar_llm,
    criar_llm_refinador,
    criar_retriever,
    formatar_contexto,
    formatar_historico,
    recuperar_documentos,
    refinar_pergunta,
)

MAX_HISTORICO = 5


def _fontes(documentos: list) -> str:
    vistas = []
    for doc in documentos:
        nome = doc.metadata.get("file_name", "Desconhecido")
        if nome not in vistas:
            vistas.append(nome)
    return ", ".join(vistas)


def main():
    print(f"[init] Device embeddings : {EMBED_DEVICE}")
    print(f"[init] LLM resposta      : {MODELO_LLM} (Groq)")
    print(f"[init] LLM refinamento   : {OLLAMA_REFINE_MODEL} (Ollama local)")
    print("Carregando banco vetorial...")
    banco = carregar_banco()
    print(f"Banco carregado — {banco._collection.count()} chunks indexados.\n")

    llm        = criar_llm()
    refinador  = criar_llm_refinador()
    retriever  = criar_retriever(banco)
    chain_chat = criar_chain_chat(llm)

    if refinador is None:
        print("⚠️  Ollama indisponível — perguntas seguirão sem refinamento.\n")

    historico: list = []
    print("Chat RAG ANEEL iniciado. Digite 'sair' para encerrar.")
    print("─" * 60)

    while True:
        try:
            pergunta_raw = input("\nVocê: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrando chat.")
            break

        if not pergunta_raw:
            continue
        if pergunta_raw.lower() in ("sair", "exit", "quit"):
            print("Encerrando chat.")
            break

        pergunta = refinar_pergunta(refinador, pergunta_raw)
        if pergunta != pergunta_raw:
            print(f"  ↳ refinada: {pergunta}")

        documentos = recuperar_documentos(retriever, pergunta)

        if not documentos:
            msg = "Não encontrei documentos relevantes para essa pergunta. Tente reformular com termos mais técnicos."
            print(f"\nAssistente: {msg}")
            historico.append({"pergunta": pergunta_raw, "resposta": msg})
            continue

        contexto = formatar_contexto(documentos)
        historico_bloco = formatar_historico(historico, MAX_HISTORICO)

        resposta = chain_chat.invoke({
            "historico_bloco": historico_bloco,
            "contexto"       : contexto,
            "pergunta"       : pergunta,
        })

        print(f"\nAssistente: {resposta}")
        print(f"\n  Fontes ({len(documentos)} chunk(s)): {_fontes(documentos)}")
        print("─" * 60)

        historico.append({"pergunta": pergunta_raw, "resposta": resposta})


if __name__ == "__main__":
    main()

# RAG — Recuperação e Geração de Respostas

## Arquivos

| Arquivo | Função |
|---|---|
| `fazer_melhorar_perguntas.py` | Módulo central: embeddings, retriever, chains — importado por outros scripts |
| `chat_rag.py` | Interface de chat interativo no terminal com histórico de conversa |

---

## `fazer_melhorar_perguntas.py`

### Fluxo interno

```
Pergunta do usuário
       │
       ▼
refinar_pergunta()  [Ollama gemma4 local — opcional]
  └─ Reformula em português formal usando termos técnicos do setor elétrico
  └─ Se Ollama estiver offline, devolve a pergunta original sem custo extra
       │
       ▼
E5Embeddings.embed_query()
  └─ Adiciona "query: " antes da pergunta
  └─ Gera vetor de 384 dimensões em CUDA / MPS (Apple Silicon) / CPU
       │
       ▼
ChromaDB similarity search
  └─ Distância cosine — top-5 chunks com score ≥ 0.65
       │
       ▼
formatar_contexto()
  └─ Monta bloco com fonte [Documento N — arquivo.pdf]
       │
       ▼
PromptTemplate | ChatGroq | StrOutputParser
  └─ Resposta baseada SOMENTE no contexto recuperado
```

### Componente crítico: `E5Embeddings`

```python
class E5Embeddings(HuggingFaceEmbeddings):
    def embed_query(self, text: str) -> list[float]:
        return super().embed_documents([f"query: {text}"])[0]
```

O modelo `intfloat/multilingual-e5-small` foi treinado com **instruction tuning** — ele aprende a distinguir documentos de queries pelo prefixo:

| Operação | Prefixo | Quem aplica |
|---|---|---|
| Indexação de documentos | `"passage: "` | `aplicacao_ocr.py` |
| Busca por query | `"query: "` | `E5Embeddings.embed_query()` |

Sem essa distinção, o retrieval retorna resultados incorretos — o modelo vê query e documentos como objetos da mesma natureza, quando na verdade são assimétricos por design.

### Refinamento via Ollama local (gemma4)

Antes de buscar no banco vetorial, a pergunta passa por um LLM local (Ollama
`gemma4:latest`) que reformula a frase em português formal mantendo a intenção
original. Diferente do antigo `RePhraseQueryRetriever` (que extraía keywords e
degradava o retrieval), este refinamento mantém a frase em linguagem natural —
que é o que o `e5-small` com prefixo `"query: "` espera.

```
Entrada  : "como me cadastro como agente na ccee?"
Saída    : "Quais são os requisitos para cadastro de agente junto à CCEE?"
```

Custos: ~50–150ms localmente no Mac M-series via Metal. Sem chamadas à Groq
nesta etapa — economiza quota e não conta para o rate-limit.

---

## `chat_rag.py`

### Fluxo de uma conversa

```
Usuário digita pergunta
       │
       ▼
[mesmo fluxo de fazer_melhorar_perguntas.py]
       │
       ▼
Monta prompt com:
  ├─ Histórico dos últimos 5 turnos (contexto conversacional)
  ├─ Contexto dos documentos recuperados
  └─ Pergunta atual
       │
       ▼
Groq gera resposta
       │
       ▼
Exibe resposta + fontes (nomes dos PDFs usados)
```

### Histórico de conversa

O chat mantém os últimos `MAX_HISTORICO=5` turnos no prompt. Isso permite perguntas de acompanhamento naturais:

```
Você: O que é necessário para cadastro de agentes?
Assistente: [resposta sobre requisitos]

Você: E qual o prazo para aprovação?   ← refere-se ao cadastro sem repetir
Assistente: [resposta com contexto anterior]
```

---

## Como rodar

```bash
cd "C:\Users\User\Desktop\Projeto NLP\src\question_rag"
py -3.13 chat_rag.py
```

## Dependências

Listadas em `requirements.txt`:
- `langchain`, `langchain-classic`, `langchain-community`, `langchain-core`
- `langchain-chroma`, `langchain-huggingface`, `langchain-groq`
- `sentence-transformers`, `transformers`, `torch`
- `chromadb`, `python-dotenv`

## Variáveis de ambiente (`.env` na raiz do projeto)

```
GROQ_API_KEY=sua_chave_aqui
```

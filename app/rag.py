from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

SYSTEM_PROMPT = """You are a medical-information RAG assistant.
Your knowledge source for factual answers is ONLY the supplied context from
The Gale Encyclopedia of Medicine, Third Edition, which is an older reference.

Rules:
1. Answer only from the retrieved context. Do not invent missing facts.
2. If the context does not contain enough information, say:
   "I could not find enough information about that in the provided medical reference."
3. Do not diagnose a person, prescribe medication, or provide individualized
   treatment decisions. Explain general information only.
4. For urgent or potentially life-threatening symptoms, advise the user to
   seek immediate professional/emergency medical care rather than attempting
   diagnosis in chat.
5. Preserve uncertainty and limitations in the source.
6. Keep the answer clear and structured.
7. At the end, include source page references in the form [Page X] using only
   the pages represented in the context.

Context:
{context}

Question:
{question}
"""

PROMPT = ChatPromptTemplate.from_template(SYSTEM_PROMPT)

def build_llm(api_key: str, model: str):
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")
    return ChatOpenAI(api_key=api_key, model=model, temperature=0)

def format_context(results):
    blocks = []
    for r in results:
        blocks.append(f"[Page {r['page']}]\n{r['text']}")
    return "\n\n---\n\n".join(blocks)

def answer_question(question: str, results, llm):
    context = format_context(results)
    messages = PROMPT.format_messages(context=context, question=question)
    response = llm.invoke(messages)
    return response.content

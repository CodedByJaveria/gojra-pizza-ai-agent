"""Optional multilingual semantic RAG using LangChain, ChromaDB, and Gemini."""

import logging
import os
from pathlib import Path

from knowledge_base import COLLECTION_NAME, CHROMA_PATH, SAMPLE_PIZZA_DATA

logger = logging.getLogger(__name__)
_vector_store = None
_answer_chain = None


def _get_components():
    """Build the LangChain retriever and Gemini answer chain when a key exists."""
    global _vector_store, _answer_chain
    if _vector_store is not None and _answer_chain is not None:
        return _vector_store, _answer_chain

    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        return None

    from langchain_chroma import Chroma
    from langchain_core.documents import Document
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

    embeddings = GoogleGenerativeAIEmbeddings(
        model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    )
    store = Chroma(
        collection_name=f"{COLLECTION_NAME}_semantic_v1",
        embedding_function=embeddings,
        persist_directory=str(Path(CHROMA_PATH).resolve()),
    )

    documents = [
        Document(page_content=item["text"], metadata={"source": item["id"]})
        for item in SAMPLE_PIZZA_DATA
    ]
    ids = [item["id"] for item in SAMPLE_PIZZA_DATA]
    saved = store.get(include=["documents"])
    saved_docs = dict(zip(saved.get("ids", []), saved.get("documents", [])))
    to_refresh = [
        (document_id, document)
        for document_id, document in zip(ids, documents)
        if saved_docs.get(document_id) != document.page_content
    ]
    stale_ids = [document_id for document_id in saved.get("ids", []) if document_id not in ids]
    if stale_ids:
        store.delete(ids=stale_ids)
    if to_refresh:
        refresh_ids = [document_id for document_id, _ in to_refresh if document_id in saved_docs]
        if refresh_ids:
            store.delete(ids=refresh_ids)
        store.add_documents(
            documents=[document for _, document in to_refresh],
            ids=[document_id for document_id, _ in to_refresh],
        )

    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite"),
        temperature=0.2,
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are Gojra Pizza's assistant. Follow the requested response language exactly. "
                "If response_language is ur, answer entirely in Urdu script and translate the "
                "relevant shop notes into natural Urdu; keep only product/brand names in English. "
                "If response_language is en, answer in English. Use only the supplied shop notes. Never make "
                "up a price, ingredient, opening time, address, delivery promise, or deal. "
                "The menu may be marked DEMO ONLY; state clearly that demo prices need shop "
                "confirmation. If the notes do not contain the answer, say you do not have "
                "that information and offer to ask the shop. Keep the reply short and natural."
            ),
            ("human", "Response language: {response_language}\nCustomer question: {question}\n\nRelevant shop notes:\n{context}"),
        ]
    )
    answer_chain = prompt | model | StrOutputParser()
    _vector_store, _answer_chain = store, answer_chain
    return _vector_store, _answer_chain


def answer_shop_question(question: str, language: str = "en") -> dict | None:
    """Return a grounded natural answer, or None when Gemini is not configured."""
    try:
        components = _get_components()
        if components is None:
            return None
        store, chain = components
        retriever = store.as_retriever(search_kwargs={"k": 3})
        documents = retriever.invoke(question)
        context = "\n\n".join(document.page_content for document in documents)
        answer = chain.invoke({
            "question": question,
            "context": context,
            "response_language": "ur" if language == "ur" else "en",
        })
        sources = [document.metadata.get("source", "shop knowledge") for document in documents]
        return {"reply": answer, "sources": sources}
    except Exception:
        # Keep ordering available if Gemini is temporarily down; never expose API details.
        logger.exception("Semantic shop Q&A is temporarily unavailable")
        return None

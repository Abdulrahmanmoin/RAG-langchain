"""
RAG Chatbot - Query Transformations

A multi-turn CLI chatbot built from `rag_from_scratch_5_to_9.ipynb`.
It indexes Lilian Weng's blog post on LLM-powered autonomous agents and answers
questions about it using five query-transformation techniques:

    1. Multi-Query        - generate 5 perspectives, union retrieved docs
    2. RAG-Fusion         - generate 4 queries, fuse with Reciprocal Rank Fusion
    3. Decomposition      - split into sub-questions, answer, synthesize
    4. Step-Back          - paraphrase to a broader question, retrieve both
    5. HyDE               - generate a hypothetical passage, retrieve on that

Usage:
    1.  pip install -r requirements.txt
    2.  Create a .env file with: OPENAI_API_KEY=sk-...
    3.  python rag_chatbot.py
"""

import os
import sys
from operator import itemgetter
from typing import List, Tuple

import bs4
from dotenv import load_dotenv
from langchain.load import dumps, loads
from langchain.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


BLOG_URL = "https://lilianweng.github.io/posts/2023-06-23-agent/"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
MODEL_NAME = "gpt-4o-mini"


# ---------------------------------------------------------------------------
# Indexing: load the blog, chunk, embed, build a retriever
# ---------------------------------------------------------------------------

def build_retriever():
    print("[setup] Loading blog post...")
    loader = WebBaseLoader(
        web_paths=(BLOG_URL,),
        bs_kwargs=dict(
            parse_only=bs4.SoupStrainer(
                class_=("post-content", "post-title", "post-header")
            )
        ),
    )
    docs = loader.load()

    print("[setup] Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    splits = splitter.split_documents(docs)

    print(f"[setup] Embedding {len(splits)} chunks (this takes a few seconds)...")
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=OpenAIEmbeddings(),
    )
    print("[setup] Index ready.\n")
    return vectorstore.as_retriever()


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _split_lines(text: str) -> List[str]:
    return [line.strip() for line in text.split("\n") if line.strip()]


def get_unique_union(documents: List[list]):
    """Flatten lists of docs from multiple queries and dedupe."""
    flat = [dumps(doc) for sublist in documents for doc in sublist]
    unique = list(set(flat))
    return [loads(d) for d in unique]


def reciprocal_rank_fusion(results: List[list], k: int = 60):
    """Combine multiple ranked lists into one using RRF."""
    fused: dict = {}
    for docs in results:
        for rank, doc in enumerate(docs):
            key = dumps(doc)
            fused[key] = fused.get(key, 0.0) + 1.0 / (rank + k)
    reranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
    return [loads(doc) for doc, _ in reranked]


def format_qa_pairs(questions: List[str], answers: List[str]) -> str:
    return "\n\n".join(
        f"Question {i}: {q}\nAnswer {i}: {a}"
        for i, (q, a) in enumerate(zip(questions, answers), start=1)
    )


# ---------------------------------------------------------------------------
# Technique 1: Multi-Query
# ---------------------------------------------------------------------------

def answer_multi_query(question: str, retriever, llm) -> str:
    template = """You are an AI language model assistant. Your task is to generate five
different versions of the given user question to retrieve relevant documents from a vector
database. By generating multiple perspectives on the user question, your goal is to help
the user overcome some of the limitations of the distance-based similarity search.
Provide these alternative questions separated by newlines. Original question: {question}"""
    prompt_perspectives = ChatPromptTemplate.from_template(template)

    generate_queries = (
        prompt_perspectives
        | llm
        | StrOutputParser()
        | (lambda x: _split_lines(x))
    )

    retrieval_chain = generate_queries | retriever.map() | get_unique_union

    rag_prompt = ChatPromptTemplate.from_template(
        "Answer the following question based on this context:\n\n{context}\n\nQuestion: {question}\n"
    )
    final_chain = (
        {"context": retrieval_chain, "question": itemgetter("question")}
        | rag_prompt
        | llm
        | StrOutputParser()
    )
    return final_chain.invoke({"question": question})


# ---------------------------------------------------------------------------
# Technique 2: RAG-Fusion
# ---------------------------------------------------------------------------

def answer_rag_fusion(question: str, retriever, llm) -> str:
    template = """You are a helpful assistant that generates multiple search queries based on a single input query.
Generate multiple search queries related to: {question}
Output (4 queries):"""
    prompt_rag_fusion = ChatPromptTemplate.from_template(template)

    generate_queries = (
        prompt_rag_fusion
        | llm
        | StrOutputParser()
        | (lambda x: _split_lines(x))
    )

    retrieval_chain = generate_queries | retriever.map() | reciprocal_rank_fusion

    rag_prompt = ChatPromptTemplate.from_template(
        "Answer the following question based on this context:\n\n{context}\n\nQuestion: {question}\n"
    )
    final_chain = (
        {"context": retrieval_chain, "question": itemgetter("question")}
        | rag_prompt
        | llm
        | StrOutputParser()
    )
    return final_chain.invoke({"question": question})


# ---------------------------------------------------------------------------
# Technique 3: Decomposition (answer-individually variant)
# ---------------------------------------------------------------------------

def answer_decomposition(question: str, retriever, llm) -> str:
    decomp_template = """You are a helpful assistant that generates multiple sub-questions related to an input question.
The goal is to break down the input into a set of sub-problems / sub-questions that can be answered in isolation.
Generate multiple search queries related to: {question}
Output (3 queries):"""
    prompt_decomp = ChatPromptTemplate.from_template(decomp_template)

    sub_question_chain = (
        prompt_decomp | llm | StrOutputParser() | (lambda x: _split_lines(x))
    )
    sub_questions = sub_question_chain.invoke({"question": question})

    rag_prompt = ChatPromptTemplate.from_template(
        "Answer the question based only on the following context:\n\n{context}\n\nQuestion: {question}"
    )
    sub_chain = rag_prompt | llm | StrOutputParser()

    answers: List[str] = []
    for sq in sub_questions:
        docs = retriever.invoke(sq)
        answers.append(sub_chain.invoke({"context": docs, "question": sq}))

    context = format_qa_pairs(sub_questions, answers)
    synth_prompt = ChatPromptTemplate.from_template(
        "Here is a set of Q+A pairs:\n\n{context}\n\n"
        "Use these to synthesize an answer to the question: {question}"
    )
    return (synth_prompt | llm | StrOutputParser()).invoke(
        {"context": context, "question": question}
    )


# ---------------------------------------------------------------------------
# Technique 4: Step-Back
# ---------------------------------------------------------------------------

def answer_step_back(question: str, retriever, llm) -> str:
    examples = [
        {
            "input": "Could the members of The Police perform lawful arrests?",
            "output": "what can the members of The Police do?",
        },
        {
            "input": "Jan Sindel's was born in what country?",
            "output": "what is Jan Sindel's personal history?",
        },
    ]
    example_prompt = ChatPromptTemplate.from_messages(
        [("human", "{input}"), ("ai", "{output}")]
    )
    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt, examples=examples
    )
    sb_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert at world knowledge. Your task is to step back "
                "and paraphrase a question to a more generic step-back question, "
                "which is easier to answer. Here are a few examples:",
            ),
            few_shot_prompt,
            ("user", "{question}"),
        ]
    )
    generate_step_back = sb_prompt | llm | StrOutputParser()

    response_prompt = ChatPromptTemplate.from_template(
        "You are an expert of world knowledge. I am going to ask you a question. "
        "Your response should be comprehensive and not contradicted with the following "
        "context if they are relevant. Otherwise, ignore them if they are not relevant.\n\n"
        "# {normal_context}\n"
        "# {step_back_context}\n\n"
        "# Original Question: {question}\n"
        "# Answer:"
    )

    chain = (
        {
            "normal_context": RunnableLambda(lambda x: x["question"]) | retriever,
            "step_back_context": generate_step_back | retriever,
            "question": lambda x: x["question"],
        }
        | response_prompt
        | llm
        | StrOutputParser()
    )
    return chain.invoke({"question": question})


# ---------------------------------------------------------------------------
# Technique 5: HyDE
# ---------------------------------------------------------------------------

def answer_hyde(question: str, retriever, llm) -> str:
    hyde_template = """Please write a scientific paper passage to answer the question
Question: {question}
Passage:"""
    prompt_hyde = ChatPromptTemplate.from_template(hyde_template)

    generate_doc_for_retrieval = prompt_hyde | llm | StrOutputParser()
    retrieval_chain = generate_doc_for_retrieval | retriever
    retrieved_docs = retrieval_chain.invoke({"question": question})

    rag_prompt = ChatPromptTemplate.from_template(
        "Answer the following question based on this context:\n\n{context}\n\nQuestion: {question}\n"
    )
    return (rag_prompt | llm | StrOutputParser()).invoke(
        {"context": retrieved_docs, "question": question}
    )


TECHNIQUES = {
    "1": ("Multi-Query", answer_multi_query),
    "2": ("RAG-Fusion", answer_rag_fusion),
    "3": ("Decomposition", answer_decomposition),
    "4": ("Step-Back", answer_step_back),
    "5": ("HyDE", answer_hyde),
}


# ---------------------------------------------------------------------------
# Multi-turn: rewrite follow-up questions into standalone ones
# ---------------------------------------------------------------------------

def condense_question(history: List[Tuple[str, str]], question: str, llm) -> str:
    """If the latest message references prior turns, rewrite it as standalone."""
    if not history:
        return question
    convo = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history[-4:])
    prompt = ChatPromptTemplate.from_template(
        "Given the conversation history below, rewrite the user's latest message into "
        "a single standalone question that can be understood without the history. "
        "If the latest message is already standalone, return it unchanged. "
        "Output only the rewritten question, nothing else.\n\n"
        "Conversation:\n{convo}\n\n"
        "Latest message: {question}\n\n"
        "Standalone question:"
    )
    rewritten = (prompt | llm | StrOutputParser()).invoke(
        {"convo": convo, "question": question}
    ).strip()
    return rewritten or question


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

BANNER = r"""
============================================================
 RAG Chatbot - Query Transformations
 Source: Lilian Weng - "LLM Powered Autonomous Agents"
 https://lilianweng.github.io/posts/2023-06-23-agent/
============================================================
"""

MENU = """
Choose a retrieval technique:
  1) Multi-Query        - 5 perspectives + unique union
  2) RAG-Fusion         - 4 queries + Reciprocal Rank Fusion
  3) Decomposition      - sub-questions answered and synthesized
  4) Step-Back          - broader paraphrase + original retrieval
  5) HyDE               - hypothetical document embeddings

Commands during chat:
  /technique   switch retrieval technique
  /reset       clear chat history
  /quit        exit
"""


def _pick_technique() -> str:
    while True:
        choice = input("Technique [1-5] (default 2 = RAG-Fusion): ").strip() or "2"
        if choice in TECHNIQUES:
            return choice
        print("Please pick a number from 1 to 5.")


def main() -> None:
    load_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY is not set. Create a .env file with:")
        print("    OPENAI_API_KEY=sk-...")
        sys.exit(1)

    print(BANNER)

    retriever = build_retriever()
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0)

    print(MENU)
    technique_key = _pick_technique()
    print(f"\nUsing: {TECHNIQUES[technique_key][0]}\n")

    history: List[Tuple[str, str]] = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in ("/quit", "/exit"):
            print("Goodbye!")
            return
        if cmd == "/reset":
            history.clear()
            print("[history cleared]\n")
            continue
        if cmd == "/technique":
            print(MENU)
            technique_key = _pick_technique()
            print(f"\nUsing: {TECHNIQUES[technique_key][0]}\n")
            continue

        standalone = condense_question(history, user_input, llm)
        _, answer_fn = TECHNIQUES[technique_key]
        try:
            answer = answer_fn(standalone, retriever, llm)
        except Exception as e:
            print(f"[error] {e}\n")
            continue

        print(f"\nAssistant: {answer}\n")
        history.append((user_input, answer))


if __name__ == "__main__":
    main()

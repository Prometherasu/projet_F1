from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

CHROMA_PATH = "data/chroma_db"


def get_retriever():
    embeddings = OpenAIEmbeddings()

    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )

    return vectorstore.as_retriever(search_kwargs={"k": 3})


def deduplicate_docs(docs):
    unique_docs = []
    seen_chunk_ids = set()

    for doc in docs:
        chunk_id = doc.metadata.get("chunk_id")

        if chunk_id is None:
            unique_docs.append(doc)
            continue

        if chunk_id not in seen_chunk_ids:
            seen_chunk_ids.add(chunk_id)
            unique_docs.append(doc)

    return unique_docs


def format_docs(docs):
    formatted = []

    for doc in docs:
        source = doc.metadata.get("source_file", "source inconnue")
        page = doc.metadata.get("page", "page inconnue")
        chunk_id = doc.metadata.get("chunk_id", "chunk inconnu")

        formatted.append(
            f"Chunk ID: {chunk_id}\n"
            f"Source: {source} | Page: {page}\n"
            f"{doc.page_content}"
        )

    return "\n\n".join(formatted)


def ask_regulation(question: str):
    retriever = get_retriever()
    docs = retriever.invoke(question)
    docs = deduplicate_docs(docs)

    context = format_docs(docs)

    prompt = ChatPromptTemplate.from_template(
        """
Tu es un assistant spécialisé en réglementation de Formule 1.

Réponds uniquement à partir du contexte fourni.
Si l'information n'est pas présente dans le contexte, dis :
"Je ne sais pas à partir des documents fournis."

Contexte :
{context}

Question :
{question}

Réponse :
"""
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    return answer, docs
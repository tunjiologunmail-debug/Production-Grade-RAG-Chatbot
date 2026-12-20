from dotenv import load_dotenv
from openai import OpenAI

from .retrieval import (
    FALLBACK_RESPONSE,
    build_prompt_messages,
    get_source_filenames,
    retrieve_context,
)


# Load credentials from the ignored local .env file when present.
load_dotenv()

CHAT_MODEL = "gpt-4o-mini"


def generate_answer(query, retrieved_chunks, client=None):
    """Generate an answer and return source filenames for its retrieved context."""
    api_client = client or OpenAI()
    response = api_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=build_prompt_messages(query, retrieved_chunks),
    )
    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("The OpenAI API returned an empty RAG response.")
    if answer.strip() == FALLBACK_RESPONSE:
        return FALLBACK_RESPONSE, []
    return answer, get_source_filenames(retrieved_chunks)


def generate_plain_answer(query, client=None):
    """Generate a baseline response without retrieval context."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("A non-empty user query is required.")

    api_client = client or OpenAI()
    response = api_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": query.strip()}],
    )
    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("The OpenAI API returned an empty plain-model response.")
    return answer


def run_rag_pipeline(query, k=3, client=None):
    """Run retrieval, prompt assembly, and generation; return answer and sources."""
    retrieved_chunks = retrieve_context(query, k=k)
    return generate_answer(query, retrieved_chunks, client=client)

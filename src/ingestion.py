from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from .source_metadata import get_source_description
except ImportError:
    from source_metadata import get_source_description


CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Embedding and persistence settings
# Use text-embedding-3-small consistently for indexing and querying. Mixing
# embedding models can produce incompatible representations and degrade retrieval.
EMBEDDING_MODEL = "text-embedding-3-small"

# Persisted vector stores avoid re-embedding documents after application restarts.
CHROMA_PERSIST_DIRECTORY = "chroma_db"


# Loader Function
def load_documents(data_dir=None):
    """Load PDFs and UTF-8 Markdown files from the knowledge-base directory.

    Knowledge-base content should be reviewed and cleaned before ingestion so that
    clear, well-formatted documents produce more reliable retrieval and answers.
    """
    source_dir = (
        Path(data_dir)
        if data_dir is not None
        else Path(__file__).resolve().parent.parent / "data"
    )
    pdf_loader = DirectoryLoader(
        str(source_dir),
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
    )
    markdown_loader = DirectoryLoader(
        str(source_dir),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = pdf_loader.load() + markdown_loader.load()
    for document in documents:
        description = get_source_description(document.metadata.get("source", ""))
        if description:
            document.metadata["description"] = description
    return documents


# Implement Chunking
def chunk_documents(documents):
    """Split documents into concise, context-preserving chunks.

    Customer-support content uses 800-character chunks with 150-character overlap
    so answers remain precise while related context is not lost across sections.
    Adjust these values when the typical document length or complexity changes.
    """
    # Short chunks improve answer precision; overlap preserves context across boundaries.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    return splitter.split_documents(documents)


# Prepare for Embedding
def prepare_chunks(documents):
    """Create and validate chunks before starting the embedding process."""
    chunks = chunk_documents(documents)

    # Embeddings require at least one non-empty chunk as their input.
    if not chunks:
        raise ValueError("No document chunks are available for embedding.")

    empty_chunks = sum(1 for chunk in chunks if not getattr(chunk, "page_content", "").strip())
    if empty_chunks:
        raise ValueError(f"Cannot embed {empty_chunks} empty document chunk(s).")

    return chunks


# Validate Output
if __name__ == "__main__":
    # Running this module directly provides a simple ingestion sanity check.
    loaded_documents = load_documents()
    chunks = prepare_chunks(loaded_documents)

    print(f"Number of documents loaded: {len(loaded_documents)}")
    print(f"Number of chunks produced: {len(chunks)}")

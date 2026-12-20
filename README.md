# Production-Grade-RAG-Chatbot

## Setup

Install the project dependencies and configure your OpenAI API key:

```bash
python -m pip install -r requirements.txt
cp .env.example .env
```

Replace the placeholder in `.env` with your key. The `.env` file is ignored by Git.

## Run the chat interface

```bash
streamlit run app.py
```

Choose a frequently asked question from the sidebar to prefill the chat input, or
enter a different question. Answers include source filenames when available.

Add PDF or Markdown knowledge-base documents to `data/`, then update the persisted
Chroma vector store:

```bash
python src/embeddings.py
```

## Run tests

```bash
python -m unittest discover -s tests -v
```
# RAG Chatbot

A FAQ chatbot built with Retrieval-Augmented Generation (RAG), using LangChain and Ollama and
running fully locally.

## FAQ Bot (`faqbot.ipynb` + `faqbot_ui.py`)

A conversational chatbot over a local document corpus, using vector search (ChromaDB with
Hugging Face embeddings) and a Streamlit UI.

## Setup

- [Ollama](https://ollama.com) running locally on `http://127.0.0.1:11434`, with the model
  pulled: `ollama pull llava:7b`
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

## Usage

Run `faqbot.ipynb` to build the index, then start the UI:

```bash
streamlit run faqbot_ui.py
```

## Directory Structure
```
├── faqbot.ipynb          # FAQ RAG pipeline
├── faqbot_ui.py          # Streamlit UI for the FAQ bot
├── requirements.txt      # Python dependencies
└── README.md
```

# AI Paper Reading Assistant

A question-answering tool for research papers, built on RAG (Retrieval-Augmented Generation). Upload an AI paper as a PDF, ask questions in natural language, and get answers with page citations you can check.

> Status: in development. Planned features are listed below and will be checked off as they are completed.

## Motivation

AI papers are long and full of terminology, so finding a specific detail takes time. If you ask a large language model directly, it is hard to tell whether the answer really comes from the paper. This project first retrieves the relevant passages from the paper, then has the model answer based on them.

## Features

- [ ] Upload and parse PDF papers
- [ ] Skip duplicate files using MD5
- [ ] Ask questions about a paper
- [ ] Show the file name and page number with each answer
- [ ] Streamlit web interface

## Workflow

![Project workflow](flowchart.svg)

## Tech Stack

| Component | Choice |
|---|---|
| Language | Python 3.12 |
| Framework | LangChain |
| LLM | Qwen (Tongyi Qianwen) |
| Embedding model | DashScope `text-embedding-v4` |
| Vector store | Chroma |
| PDF parsing | PyPDFLoader |
| Interface | Streamlit |

## Project Structure (planned)

```
├── app.py              # Web interface
├── knowledge_base.py   # Parsing, splitting, indexing
├── rag.py              # Retrieval and answering
├── config_data.py      # Configuration
└── requirements.txt    # Dependencies
```

## Getting Started

These steps will apply once the code is complete.

1. Install dependencies: `pip install -r requirements.txt`
2. Set the `DASHSCOPE_API_KEY` environment variable (your Alibaba Cloud Model Studio API key; never put it in the code)
3. Run: `python -m streamlit run app.py`

## Current Limitations

- The first version handles text only; images, formulas and tables are not parsed.
- Text order may be wrong in two-column papers.
- Conversation history is not saved long-term.

## Evaluation (to be added)

Prepare a set of test questions, record whether the retrieved passages are correct and whether the answers match the paper, and compare results across different chunking settings.

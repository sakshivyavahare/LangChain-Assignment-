# 📚 LangChain Character Extractor

A specialized RAG (Retrieval-Augmented Generation) pipeline that extracts structured character profiles from narrative text. Built with **LangChain**, **MistralAI**, and **ChromaDB**.

## 🚀 Features

* **Smart Ingestion:** Converts unstructured story text into semantic vector embeddings.
* **Contextual Search:** Retrieves only the relevant story segments for a specific character.
* **Structured Output:** Uses **Pydantic** to force the LLM to return strict JSON data (no conversational fluff).
* **Edge Case Handling:** Gracefully handles missing characters or empty contexts without crashing.

## 🛠️ Architecture

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Orchestrator** | [LangChain](https://www.langchain.com/) | Manages the flow of data between the app, database, and LLM. |
| **LLM & Embeddings** | [Mistral AI](https://mistral.ai/) | `mistral-embed` for vectorizing text; `open-mistral-7b` for reasoning. |
| **Vector Database** | [ChromaDB](https://www.trychroma.com/) | Stores embeddings locally for fast semantic retrieval. |
| **Validation** | [Pydantic](https://docs.pydantic.dev/) | Ensures output adheres to the strict `CharacterProfile` JSON schema. |

## 📦 Installation

1.  **Clone the repository** (if using git):
    ```bash
    git clone <your-repo-url>
    cd langchain-assignment
    ```

2.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Setup Environment Variables:**
    Create a `.env` file in the root directory and add your Mistral API key:
    ```env
    MISTRAL_API_KEY=your_actual_api_key_here
    ```

4.  **Prepare Data:**
    Ensure you have a `dataset/` folder containing your `.txt` story files.

## 💻 Usage

### 1. Ingest Data (Run Once)
Process the raw text files and build the vector database.
```bash
python ingest.py dataset
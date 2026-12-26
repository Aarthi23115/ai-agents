# AI Agents – Multi-Tool Agent (Weather, Google Search, Calculator)

AI agents built with **Python** and **LangChain**. An LLM decides on its own **which
tool to call** for each question, then answers in natural language.

## ⭐ Main agent: `multi_tool_agent.py`

One agent with **four tools** and **conversation memory**:

| Tool | Used for |
|---|---|
| `get_weather(city)` | Live temperature, humidity and wind speed for any city (Open-Meteo REST APIs) |
| `google_search(query)` | Up-to-date information from Google (Serper API) |
| `add_numbers(a, b)` | Addition |
| `multiply_numbers(a, b)` | Multiplication |

The agent picks the right tool for each question and can use **several tools for one
question**, for example *"What's the weather in Hyderabad and what is 25 × 4?"*.
It also remembers earlier messages in the same chat (LangGraph `MemorySaver`
checkpointer with a `thread_id`).

## Agentic RAG Assistant: `rag_agent.py`

A **Streamlit** app to chat with your own PDF documents:

1. Upload one or more PDF files.
2. The text is split into overlapping chunks (1000 characters, 200 overlap), turned
   into embeddings and stored in an in-memory vector store.
3. The agent calls its `retrieve_context` tool to find the 4 most relevant chunks.
4. It is instructed to answer only from those chunks, and to say *"I don't know"*
   when the answer is not in the documents.

It also remembers earlier questions in the same chat. Uploaded PDFs stay in a local
`doc_files/` folder, which git ignores; their text is sent to the embedding and LLM
APIs to answer questions.

## Single-purpose agents (learning steps)

| File | Agent |
|---|---|
| `weather_agent.py` | Weather agent with the `get_weather` tool (Google Gemini) |
| `search_agent.py` | Google Search agent with conversation memory (Groq) |
| `math_agent.py` | Math agent that always uses calculator tools (GPT-4o-mini via OpenRouter) |

## How it works

```
User question → LLM agent → decides: answer directly OR call one or more tools
                               ↓
        tool results (weather data / search results / calculations)
                               ↓
                     LLM writes the final answer
```

Each tool is a Python function turned into a LangChain tool with the `@tool`
decorator (see `tools.py`). Its docstring tells the LLM what the tool does and
which arguments it needs.

## Tech stack

- **Python**
- **LangChain** – `create_agent`, `@tool`
- **LangGraph** – memory checkpointer
- **LLMs** – Groq-hosted model, Google Gemini, GPT-4o-mini (OpenRouter)
- **RAG** – PDF loader, text splitter, Gemini embeddings, in-memory vector store
- **Streamlit** – chat interface for the RAG assistant
- **REST APIs** – Open-Meteo (weather), Serper (Google search)

## Setup

```bash
git clone https://github.com/Aarthi23115/ai-agents.git
cd ai-agents
python -m venv venv
venv\Scripts\activate        # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your own API keys. The `.env` file is
listed in `.gitignore`, so keys are never committed.

## Run

```bash
python multi_tool_agent.py   # main agent - type quit / exit / bye to stop
streamlit run rag_agent.py   # Agentic RAG assistant - opens in the browser
python weather_agent.py
python search_agent.py
python math_agent.py
```

## Try these questions

- "What is the current temperature in Hyderabad?"
- "What is 12 * 8 + 5?"
- "What are the latest updates in AI this week?"
- "What's the weather in London, and what is 25 * 4?"  ← uses two tools
- "And what about Mumbai?"  ← uses memory of the previous question

## Author

**Aarthi Erra** – [LinkedIn](https://www.linkedin.com/in/aarthi-erra-60142a338/)

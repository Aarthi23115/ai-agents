# AI Agents – Weather, Google Search and Math Agents

Three small AI agents built with **Python** and **LangChain**. In each one, an LLM
decides on its own **when to call a tool**, then answers in natural language.

| Agent | What it does | Tools |
|---|---|---|
| **Weather Agent** (`weather_agent.py`) | Answers weather questions for any city with live temperature, humidity and wind speed | Custom `get_weather(city)` tool using the Open-Meteo geocoding and forecast REST APIs |
| **Search Agent** (`search_agent.py`) | Answers any question with up-to-date information from Google, and remembers earlier messages in the chat | Google Search (Serper API) + conversation memory (LangGraph `MemorySaver`) |
| **Math Agent** (`math_agent.py`) | Solves multi-step calculations such as "what is 2 + 30 × 10?" by always using tools instead of guessing | `add_numbers`, `multiply_numbers` |

## How it works

```
User question → LLM agent → decides: answer directly OR call a tool
                               ↓
              tool result (weather data / search results / sum)
                               ↓
                     LLM writes the final answer
```

Each tool is a Python function turned into a LangChain tool with the `@tool`
decorator. Its docstring tells the LLM what the tool does and which arguments it needs.

## Tech stack

- **Python**
- **LangChain** – `create_agent`, `@tool`
- **LangGraph** – memory checkpointer (search agent)
- **LLMs** – Google Gemini (weather), a Groq-hosted model (search), GPT-4o-mini via OpenRouter (math)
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
python weather_agent.py
python search_agent.py      # type quit / exit / bye to stop
python math_agent.py
```

## Example questions

- *Weather:* "What is the current temperature in Hyderabad?"
- *Search:* "What are the latest updates in AI this week?" then "Tell me more about the first one" (memory)
- *Math:* "What is 2 + 30 * 10?"

## Author

**Aarthi Erra** – [LinkedIn](https://www.linkedin.com/in/aarthi-erra-60142a338/)

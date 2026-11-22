"""Multi-Tool AI Agent with conversation memory.

One LLM agent (LangChain) that chooses the right tool for each question:
  - get_weather      -> live weather for any city (Open-Meteo REST APIs)
  - google_search    -> up-to-date information from Google (Serper API)
  - add_numbers      -> addition
  - multiply_numbers -> multiplication

It can use more than one tool for a single question, e.g.
"What's the weather in Hyderabad and what is 25 * 4?", and it remembers
earlier messages in the chat (LangGraph MemorySaver checkpointer).
"""
from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver

from tools import ALL_TOOLS

llm = ChatGroq(model="openai/gpt-oss-20b")
memory = MemorySaver()

agent = create_agent(
    model=llm,
    tools=ALL_TOOLS,
    checkpointer=memory,
    system_prompt=(
        "You are a helpful AI assistant with tools.\n"
        "- For weather questions, use get_weather.\n"
        "- For current events or facts you are not sure about, use google_search.\n"
        "- For calculations, always use add_numbers and multiply_numbers; never calculate in your head.\n"
        "If a question has several parts, use every tool you need, then give one clear answer."
    ),
)


def chat() -> None:
    print("Multi-tool agent ready (weather, Google search, calculator).")
    print("Type 'quit', 'exit' or 'bye' to stop.\n")
    config = {"configurable": {"thread_id": "chat-1"}}
    while True:
        query = input("user: ").strip()
        if not query:
            continue
        if query.lower() in ["quit", "bye", "exit"]:
            print("good bye👋")
            break
        response = agent.invoke({"messages": [{"role": "user", "content": query}]}, config)
        print("AI:", response["messages"][-1].content, "\n")


if __name__ == "__main__":
    chat()

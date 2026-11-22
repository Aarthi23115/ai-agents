"""Google Search AI Agent with conversation memory.

An LLM agent (LangChain) that decides when to search Google (Serper API)
to answer questions with up-to-date information, and remembers earlier
messages in the chat using a LangGraph MemorySaver checkpointer.
"""
from dotenv import load_dotenv

load_dotenv()

from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver

llm = ChatGroq(model="openai/gpt-oss-20b")
search = GoogleSerperAPIWrapper()
memory = MemorySaver()

agent = create_agent(
    model=llm,
    tools=[search.run],
    checkpointer=memory,
    system_prompt=(
        "You are a helpful assistant. Use Google search when a question "
        "needs current or factual information, and answer clearly."
    ),
)

if __name__ == "__main__":
    print("Search agent ready. Type 'quit', 'exit' or 'bye' to stop.")
    while True:
        query = input("user: ")
        if query.strip().lower() in ["quit", "bye", "exit"]:
            print("good bye👋")
            break
        response = agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            {"configurable": {"thread_id": "A1"}},
        )
        print("AI:", response["messages"][-1].content)

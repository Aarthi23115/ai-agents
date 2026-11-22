"""Math AI Agent (calculator tools).

An LLM agent (LangChain) that always uses tools for calculation instead of
guessing. It has two tools - add_numbers and multiply_numbers - and works out
multi-step questions such as "what is 2 + 30 * 10?" by calling them in order.
"""
import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()


@tool
def add_numbers(a: int, b: int):
    """
    It will return the sum of two numbers.

    Args:
        a: number one
        b: number two
    """
    return a + b


@tool
def multiply_numbers(a: int, b: int):
    """
    It will return the product of two numbers.

    Args:
        a: number one
        b: number two
    """
    return a * b


llm = ChatOpenAI(
    model="openai/gpt-4o-mini",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

agent = create_agent(
    model=llm,
    tools=[add_numbers, multiply_numbers],
    system_prompt="You are a math teacher. Always use tools for calculation. Don't use LaTeX.",
)

if __name__ == "__main__":
    question = input("Ask a math question: ")
    response = agent.invoke({"messages": [{"role": "user", "content": question}]})
    print("AI:", response["messages"][-1].content)

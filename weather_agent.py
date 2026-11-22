"""Weather AI Agent.

An LLM agent (LangChain) that answers weather questions in natural language.
It decides on its own when to call a custom get_weather(city) tool, which uses
the Open-Meteo geocoding and forecast REST APIs (no API key needed).
"""
import os

import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


@tool
def get_weather(city: str) -> str:
    """
    Get the current weather information for a given city.

    Args:
        city: Name of the city.
    """
    # Find the city's coordinates
    geo_url = "https://geocoding-api.open-meteo.com/v1/search"
    geo_params = {"name": city, "count": 1, "language": "en", "format": "json"}

    geo_response = requests.get(geo_url, params=geo_params)
    geo_response.raise_for_status()

    locations = geo_response.json().get("results")
    if not locations:
        return f"Sorry, I couldn't find the city {city}."

    latitude = locations[0]["latitude"]
    longitude = locations[0]["longitude"]
    city_name = locations[0]["name"]
    country = locations[0].get("country", "")

    # Get current weather
    weather_url = "https://api.open-meteo.com/v1/forecast"
    weather_params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
    }

    weather_response = requests.get(weather_url, params=weather_params)
    weather_response.raise_for_status()

    current = weather_response.json()["current"]

    return (
        f"Current weather in {city_name}, {country}: "
        f"Temperature: {current['temperature_2m']}°C, "
        f"Humidity: {current['relative_humidity_2m']}%, "
        f"Wind speed: {current['wind_speed_10m']} km/h."
    )


# Gemini model name is read from .env (GEMINI_MODEL) so it is easy to change.
llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))

agent = create_agent(
    model=llm,
    tools=[get_weather],
    system_prompt="""
    You are a helpful Weather AI Assistant.
    Always use the get_weather tool when users ask about weather.
    Give clear and simple answers.
    Mention temperature, humidity and wind speed.
    """,
)


def answer_text(message) -> str:
    """Gemini can return text as a string or as a list of content blocks."""
    content = message.content
    if isinstance(content, list):
        return " ".join(block.get("text", "") for block in content if isinstance(block, dict))
    return content


if __name__ == "__main__":
    question = input("Ask about the weather: ")
    response = agent.invoke({"messages": [{"role": "user", "content": question}]})
    print("AI:", answer_text(response["messages"][-1]))

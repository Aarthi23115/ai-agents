"""Tools shared by the multi-tool agent.

Each function becomes a LangChain tool with the @tool decorator. The docstring
tells the LLM what the tool does and which arguments it needs, so the agent can
decide which tool to call for a question.
"""
import requests
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_core.tools import tool


@tool
def get_weather(city: str) -> str:
    """
    Get the current weather (temperature, humidity, wind speed) for a city.
    Use this for any question about weather or temperature.

    Args:
        city: Name of the city.
    """
    geo_response = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "en", "format": "json"},
        timeout=10,
    )
    geo_response.raise_for_status()

    locations = geo_response.json().get("results")
    if not locations:
        return f"Sorry, I couldn't find the city {city}."

    place = locations[0]
    weather_response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
        },
        timeout=10,
    )
    weather_response.raise_for_status()
    current = weather_response.json()["current"]

    return (
        f"Current weather in {place['name']}, {place.get('country', '')}: "
        f"Temperature: {current['temperature_2m']}°C, "
        f"Humidity: {current['relative_humidity_2m']}%, "
        f"Wind speed: {current['wind_speed_10m']} km/h."
    )


@tool
def google_search(query: str) -> str:
    """
    Search Google for current or factual information (news, facts, people,
    events). Use this when the question needs up-to-date information.

    Args:
        query: What to search for.
    """
    return GoogleSerperAPIWrapper().run(query)


@tool
def add_numbers(a: float, b: float) -> float:
    """
    Return the sum of two numbers. Use this for addition.

    Args:
        a: first number
        b: second number
    """
    return a + b


@tool
def multiply_numbers(a: float, b: float) -> float:
    """
    Return the product of two numbers. Use this for multiplication.

    Args:
        a: first number
        b: second number
    """
    return a * b


ALL_TOOLS = [get_weather, google_search, add_numbers, multiply_numbers]

#!/usr/bin/env python3
"""
CLI agent powered by OpenRouter LLMs with RAG and dynamic personas.

- Calls OpenRouter API for generation and tool calling
- Uses a local zero-shot classifier for lightweight intent/persona detection
- Supports RAG queries from loaded documents via FAISS + sentence-transformers
"""
import os
import sys
import json
import requests
from pathlib import Path
from dotenv import load_dotenv
from jinja2 import Environment, FileSystemLoader
from rag_system import RAGSystem
from transformers import pipeline

load_dotenv()

# Ensure stdout handles Unicode/emoji on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Initialize RAG system
rag = RAGSystem()
rag.load_documents('data/')
rag.build_index()

# Classifier is lazy-loaded on first use to avoid blocking startup
_classifier = None

def get_classifier():
    global _classifier
    if _classifier is None:
        print("Loading classifier (first use)...")
        _classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    return _classifier

API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL = os.getenv("MODEL", "openai/gpt-4o-mini")
API_URL = os.getenv("OPENROUTER_API_URL", "https://openrouter.ai/api/v1/chat/completions")
WEATHER_API_KEY = os.getenv("OPENWEATHERMAP_API_KEY", "")
HISTORY_FILE = Path(__file__).parent / "history.json"

# Setup Jinja2 template environment
PROMPTS_DIR = Path(__file__).parent / "prompts"
jinja_env = Environment(loader=FileSystemLoader(PROMPTS_DIR))

# Available personas
PERSONAS = ["assistant", "friend", "expert", "comedian", "coach"]
DEFAULT_PERSONA = "assistant"

# Tool definitions for the model
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city. Use this when the user asks about weather conditions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The city name, e.g. 'London', 'New York', 'Tokyo'"
                    },
                    "units": {
                        "type": "string",
                        "enum": ["metric", "imperial"],
                        "description": "Temperature units: 'metric' for Celsius, 'imperial' for Fahrenheit"
                    }
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information, news, or general knowledge. Use this when the user asks questions that require up-to-date information or when you need to look up facts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query, e.g. 'latest news about AI', 'population of Tokyo', 'current stock price of Apple'"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default: 5, max: 10)",
                        "default": 5,
                        "minimum": 1,
                        "maximum": 10
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "rag_query",
            "description": "Query the RAG system for information from loaded documents. Use this when the user asks questions that can be answered from the knowledge base.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The question to ask the RAG system"
                    }
                },
                "required": ["query"]
            }
        }
    }
]


def get_weather(city: str, units: str = "metric") -> str:
    """Fetch current weather from OpenWeatherMap API."""
    if not WEATHER_API_KEY:
        return "Error: OPENWEATHERMAP_API_KEY not set in .env file. Get a free key at https://openweathermap.org/api"
    
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": city,
        "appid": WEATHER_API_KEY,
        "units": units
    }
    
    try:
        resp = requests.get(url, params=params, timeout=10)
        if resp.status_code == 404:
            return f"City '{city}' not found. Please check the spelling."
        resp.raise_for_status()
        data = resp.json()
        
        temp = data["main"]["temp"]
        feels_like = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]
        description = data["weather"][0]["description"]
        wind_speed = data["wind"]["speed"]
        city_name = data["name"]
        country = data["sys"]["country"]
        
        unit_symbol = "°C" if units == "metric" else "°F"
        speed_unit = "m/s" if units == "metric" else "mph"
        
        return (
            f"Weather in {city_name}, {country}:\n"
            f"• Condition: {description.capitalize()}\n"
            f"• Temperature: {temp}{unit_symbol} (feels like {feels_like}{unit_symbol})\n"
            f"• Humidity: {humidity}%\n"
            f"• Wind: {wind_speed} {speed_unit}"
        )
    except requests.RequestException as e:
        return f"Error fetching weather: {e}"


def web_search(query: str, max_results: int = 5) -> str:
    """Provide web search guidance and attempt to fetch information using available free APIs."""
    try:
        # Try multiple free APIs as fallbacks
        
        # 1. Try DuckDuckGo Instant Answer (sometimes works)
        try:
            dd_url = "https://api.duckduckgo.com/"
            dd_params = {
                "q": query,
                "format": "json",
                "no_html": "1",
                "skip_disambig": "1"
            }
            
            dd_resp = requests.get(dd_url, params=dd_params, timeout=5)
            
            if dd_resp.status_code == 200:
                dd_data = dd_resp.json()
                
                results = []
                
                if dd_data.get("Answer"):
                    results.append(f"Answer: {dd_data['Answer']}")
                
                if dd_data.get("AbstractText"):
                    results.append(f"Summary: {dd_data['AbstractText']}")
                
                if dd_data.get("Definition"):
                    results.append(f"Definition: {dd_data['Definition']}")
                
                if results:
                    return f"Search results for '{query}':\n" + "\n\n".join(results[:max_results])
        except:
            pass  # Continue to other APIs
        
        # 2. Try Wikipedia (with user agent)
        try:
            headers = {
                'User-Agent': 'AI-Agent/1.0 (educational purposes)'
            }
            wiki_query = query.replace(" ", "_").replace("?", "").replace("&", "and")
            wiki_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{wiki_query}"
            
            wiki_resp = requests.get(wiki_url, headers=headers, timeout=5)
            
            if wiki_resp.status_code == 200:
                wiki_data = wiki_resp.json()
                if wiki_data.get("extract"):
                    return f"Wikipedia summary for '{query}':\n{wiki_data['extract']}\n\nSource: {wiki_data.get('content_urls', {}).get('desktop', {}).get('page', 'Wikipedia')}"
        except:
            pass  # Continue to fallback
        
        # 3. Provide helpful guidance when APIs are unavailable
        return f"I'd help you search for '{query}', but the free search APIs are currently limited. Here's what I can suggest:\n\n• For current news: Check Google News, BBC, or CNN\n• For facts: Try Wikipedia directly\n• For research: Use Google Scholar or academic databases\n• For real-time info: Consider getting a premium API key from SerpAPI or similar services\n\nBased on my training data, I can still provide general knowledge about this topic if you'd like!"
        
    except requests.RequestException as e:
        return f"Error performing web search: {e}"
    except Exception as e:
        return f"Error processing search results: {e}"


def execute_tool(tool_name: str, arguments: dict) -> str:
    """Execute a tool and return the result."""
    if tool_name == "get_weather":
        return get_weather(
            city=arguments.get("city", ""),
            units=arguments.get("units", "metric")
        )
    elif tool_name == "web_search":
        return web_search(
            query=arguments.get("query", ""),
            max_results=arguments.get("max_results", 5)
        )
    elif tool_name == "rag_query":
        query = arguments.get("query", "")
        docs = rag.retrieve(query)
        if not docs:
            return "No relevant information found in the knowledge base."
        return "\n\n---\n\n".join(docs)
    return f"Unknown tool: {tool_name}"

# Chat history to maintain conversation context
chat_history: list[dict] = []

# Current persona (can change based on user intent)
current_persona: str = DEFAULT_PERSONA


def load_prompt(persona: str, **kwargs) -> str:
    """Load and render a Jinja2 prompt template."""
    try:
        template = jinja_env.get_template(f"{persona}.j2")
        return template.render(tools=TOOLS, **kwargs)
    except Exception as e:
        print(f"Warning: Could not load {persona}.j2, using default. Error: {e}")
        template = jinja_env.get_template("assistant.j2")
        return template.render(tools=TOOLS, **kwargs)


def classify_intent(user_message: str) -> str:
    """Use local model to classify user intent and determine persona."""
    try:
        result = get_classifier()(user_message, candidate_labels=PERSONAS)
        return result['labels'][0]
    except Exception as e:
        print(f"Warning: Local classification failed: {e}")
        return DEFAULT_PERSONA


def load_history() -> list[dict]:
    """Load conversation history from disk."""
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return []
    return []


def save_history(history: list[dict]) -> None:
    """Persist conversation history to disk."""
    try:
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2)
    except OSError:
        pass


def generate(messages: list[dict], system_prompt: str, max_tokens: int = 1024, temperature: float = 0.7) -> tuple[str, list]:
    """Call OpenRouter and return (text, tool_calls)."""
    if not API_KEY:
        return "Error: OPENROUTER_API_KEY not set in .env file.", []

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system_prompt}] + messages,
        "tools": TOOLS,
        "tool_choice": "auto",
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    resp = requests.post(API_URL, headers=headers, json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    message = data["choices"][0]["message"]
    text = message.get("content") or ""
    tool_calls = message.get("tool_calls") or []
    return text, tool_calls


def process_with_tools(messages: list[dict], system_prompt: str) -> str:
    """Process a request, handling any tool calls."""
    text, tool_calls = generate(messages, system_prompt)
    
    # If no tool calls, return the text directly
    if not tool_calls:
        return text
    
    # Add assistant message with tool calls to history
    assistant_msg = {"role": "assistant", "content": text, "tool_calls": tool_calls}
    messages.append(assistant_msg)
    
    # Process each tool call
    for tool_call in tool_calls:
        tool_name = tool_call["function"]["name"]
        try:
            arguments = json.loads(tool_call["function"]["arguments"])
        except json.JSONDecodeError:
            arguments = {}
        
        print(f"\n🔧 Calling tool: {tool_name}({arguments})")
        result = execute_tool(tool_name, arguments)
        print(f"📍 Result: {result}")
        
        # Add tool result to messages
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": result
        })
    
    # Get final response after tool execution
    final_text, _ = generate(messages, system_prompt)
    return final_text


def main() -> None:
    global chat_history, current_persona
    chat_history = load_history()
    if chat_history:
        print(f"Resumed conversation ({len([m for m in chat_history if m['role'] == 'user'])} previous messages). Type 'clear' to start fresh.")
    print(f"Agent ready (model={MODEL}). Type 'exit' or Ctrl-C to quit.")
    print("Commands: 'clear' to reset history, 'history' to show conversation")
    print(f"          'persona' to show current, 'persona <name>' to set (assistant/friend/expert/comedian/coach)")
    print("          Or just chat - persona auto-detected from your message!")
    try:
        while True:
            user = input("\nYou: ")
            if user.strip().lower() in ("exit", "quit"):
                break
            if user.strip().lower() == "clear":
                chat_history = []
                current_persona = DEFAULT_PERSONA
                HISTORY_FILE.unlink(missing_ok=True)
                print("Chat history cleared. Persona reset to default.")
                continue
            if user.strip().lower() == "history":
                visible = [m for m in chat_history if m["role"] in ("user", "assistant") and not m.get("tool_calls")]
                if not visible:
                    print("No chat history yet.")
                else:
                    print("\n--- Chat History ---")
                    for msg in visible:
                        label = "You" if msg["role"] == "user" else "Agent"
                        content = msg.get("content") or ""
                        print(f"{label}: {content[:100]}{'...' if len(content) > 100 else ''}")
                    print("--- End History ---")
                continue
            if user.strip().lower() == "persona":
                print(f"Current persona: {current_persona}")
                continue
            if user.strip().lower().startswith("persona "):
                new_persona = user.strip().lower().split(" ", 1)[1]
                if new_persona in PERSONAS:
                    current_persona = new_persona
                    print(f"✅ Persona set to: {current_persona}")
                else:
                    print(f"❌ Unknown persona. Available: {', '.join(PERSONAS)}")
                continue
            try:
                # Re-classify persona on every message so the agent stays dynamic
                detected_persona = classify_intent(user)
                if detected_persona != current_persona:
                    current_persona = detected_persona
                    print(f"🎭 Switching persona: {current_persona}")

                # Load the appropriate system prompt
                system_prompt = load_prompt(current_persona)

                # Add user message to history
                chat_history.append({"role": "user", "content": user})
                # Get response with full history (handles tool calls)
                answer = process_with_tools(chat_history, system_prompt)
                # Add assistant response to history
                chat_history.append({"role": "assistant", "content": answer})
                save_history(chat_history)
                print("\nAgent:", answer.strip())
            except Exception as e:
                if chat_history and chat_history[-1]["role"] == "user":
                    chat_history.pop()
                print("Error:", e)
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye")


if __name__ == "__main__":
    main()

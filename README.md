# AI Agent with Dynamic Personas

A CLI chatbot powered by OpenRouter LLMs that switches personality based on what you need. It remembers conversations, calls real tools (weather, web search, RAG), and adapts its behavior automatically.

## 🤖 What is an AI Agent?

An AI agent is like a helpful assistant that can:
- **Understand** what you want to talk about
- **Remember** previous conversations
- **Use tools** to get real information (weather, search, knowledge base)
- **Adapt** its personality based on your needs

The agent automatically detects what kind of conversation you want and switches to the right "personality" (called a persona).

## 🎭 Personas (Personalities)

The agent has 5 personalities it can switch between:

### 🤝 Assistant (Default)
- Professional and helpful
- Good for work, questions, or general help
- Clear, accurate, and thorough responses

### 👫 Friend
- Casual and friendly
- Uses emojis and contractions
- Great for chatting, venting, or casual conversations

### 🧠 Expert
- Highly knowledgeable and technical
- Provides detailed explanations with proper terminology
- Best for complex topics or professional advice

### 🎪 Comedian
- Funny and entertaining
- Makes jokes and puns
- Light-hearted and playful

### 🏆 Coach
- Motivational and supportive
- Provides goal-setting and action plans
- Great for motivation, advice, or overcoming obstacles

## 🔧 How It Works

### 1. **Intent Classification**
When you send your first message, a local model (facebook/bart-large-mnli) classifies your intent and picks a persona — no API cost:
- "I need help with my computer" → Expert persona
- "Hey buddy, I'm bored" → Friend persona
- "I want to reach my goals" → Coach persona

### 2. **Tool Calling**
The LLM decides when to call tools and passes structured arguments. Tools run locally and results are fed back to the LLM for a final answer:
- **Weather Tool**: Fetches live data from OpenWeatherMap API
- **Web Search Tool**: Queries DuckDuckGo and Wikipedia (no API key needed)
- **RAG Tool**: Retrieves relevant chunks from your local knowledge base (FAISS) and lets the LLM synthesize an answer

### 3. **RAG (Retrieval-Augmented Generation)**
Documents in `data/` are embedded with `sentence-transformers` and indexed in FAISS. When a question matches the knowledge base, the agent retrieves the relevant text and uses it to ground its answer.

### 4. **Chat History**
- Remembers your entire conversation
- Uses context to give better responses
- Each persona maintains its own conversation style

### 5. **Dynamic Prompts**
- Uses Jinja2 templates to define each personality
- Templates make it easy to customize or add personas

## 🛠️ Setup Instructions

### Prerequisites
- Python 3.8 or higher
- Internet connection (for OpenRouter and weather API calls)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Get API Keys

#### OpenRouter API Key (Required)
1. Go to [OpenRouter.ai](https://openrouter.ai)
2. Sign up and go to API Keys
3. Create and copy a new key

#### OpenWeatherMap API Key (Optional — for weather tool)
1. Go to [OpenWeatherMap.org](https://openweathermap.org/api)
2. Sign up for a free account and copy your key

### 3. Create Environment File
Create a `.env` file in the project root:

```env
# Required
OPENROUTER_API_KEY=your_openrouter_key_here

# Optional: weather tool
OPENWEATHERMAP_API_KEY=your_weather_key_here

# Optional: change the model (default: openai/gpt-4o-mini)
MODEL=openai/gpt-4o-mini
```

### 4. Run the Agent
```bash
python agent.py
```

## 💬 How to Use

### Basic Chat
```
Agent ready (model=openai/gpt-4o-mini). Type 'exit' or Ctrl-C to quit.
Commands: 'clear' to reset history, 'history' to show conversation
          'persona' to show current, 'persona <name>' to set (assistant/friend/expert/comedian/coach)
          Or just chat - persona auto-detected from your message!

You: What's the weather in Tokyo?
🎭 Detected persona: assistant
🔧 Calling tool: get_weather({'city': 'Tokyo'})
📍 Result: Weather in Tokyo, JP:
• Condition: Clear sky
• Temperature: 15°C (feels like 14°C)
• Humidity: 72%
• Wind: 2.1 m/s

Agent: The weather in Tokyo is currently clear with a temperature of 15°C...

You: What is RAG?
🎭 Detected persona: expert
🔧 Calling tool: rag_query({'query': 'What is RAG?'})
📍 Result: RAG (Retrieval-Augmented Generation) is a technique...

Agent: RAG combines retrieval with generation to ground AI responses in real documents...
```

### Commands

| Command | Description |
|---------|-------------|
| `exit` or `quit` | Exit the program |
| `clear` | Reset chat history and persona |
| `history` | Show conversation history |
| `persona` | Show current persona |
| `persona assistant` | Manually set to assistant mode |
| `persona friend` | Manually set to friend mode |
| `persona expert` | Manually set to expert mode |
| `persona comedian` | Manually set to comedian mode |
| `persona coach` | Manually set to coach mode |

### Examples

#### Friend Mode (Auto-detected)
```
You: Hey buddy, I'm having a rough day
🎭 Detected persona: friend
Agent: Aww, I'm sorry to hear that! 😔 What's going on? I'm here to listen...
```

#### Expert Mode (Auto-detected)
```
You: Explain how neural networks work
🎭 Detected persona: expert
Agent: Neural networks are computational models inspired by biological neural networks...
```

#### Coach Mode (Auto-detected)
```
You: I'm struggling with procrastination and need help staying motivated
🎭 Detected persona: coach
Agent: I hear you! Let's break this down and build an action plan together...
```

## 📁 Project Structure

```
chameleon-agent/
├── agent.py              # Main agent — OpenRouter calls, tool execution, chat loop
├── rag_system.py         # RAG system — FAISS index, embedding, retrieval
├── rag_main.py           # Standalone RAG entry point
├── requirements.txt      # Python dependencies
├── README.md             # This file
├── FUTURE_ENHANCEMENTS.md # Enhancement roadmap
├── data/                 # Knowledge base documents (.txt files)
│   └── sample.txt
├── prompts/              # Jinja2 persona templates
│   ├── assistant.j2
│   ├── friend.j2
│   ├── expert.j2
│   ├── comedian.j2
│   └── coach.j2
└── .env                  # API keys (never commit this)
```

## 🧠 Key Concepts Explained

### OpenRouter
- A single API that routes to many LLM providers (OpenAI, Anthropic, Meta, etc.)
- Pay per token, choose any model via `MODEL=` in `.env`
- See [openrouter.ai/models](https://openrouter.ai/models) for the full list

### Tool Calling
- The LLM decides when and how to call a tool, outputting structured JSON arguments
- The agent runs the tool locally and feeds the result back to the LLM
- This is what makes weather, search, and RAG work automatically

### RAG (Retrieval-Augmented Generation)
- Documents are embedded into vectors and stored in a FAISS index
- Queries are matched by semantic similarity, not keyword search
- Retrieved text is passed to the LLM as context so answers are grounded in your data

### Intent Classification
- Runs locally using `facebook/bart-large-mnli` (zero-shot classification)
- No API call or cost — classifies your first message into one of the 5 personas
- Falls back to `assistant` if classification fails

### Jinja2 Templates
- Each persona is a `.j2` file in `prompts/` defining its personality and tone
- Templates receive the tool list at render time so the LLM knows what tools are available

## 🔧 Customization

### Adding New Personas
1. Create a new `.j2` file in `prompts/`
2. Add the persona name to `PERSONAS` in `agent.py`

### Adding Knowledge Base Documents
Drop `.txt` files into `data/` — they are indexed automatically on startup.

### Adding New Tools
1. Add a tool definition to `TOOLS` in `agent.py`
2. Write the function that executes it
3. Add a branch in `execute_tool()`

### Switching Models
Set `MODEL` in `.env` to any OpenRouter model, e.g.:
```env
MODEL=anthropic/claude-3.5-sonnet
MODEL=meta-llama/llama-3-70b-instruct
MODEL=openai/gpt-4-turbo
```

## 🚨 Troubleshooting

### API errors / no response
- Check that `OPENROUTER_API_KEY` is set correctly in `.env`
- No spaces around `=`, no quotes around the value
- Verify you have credits at [openrouter.ai](https://openrouter.ai)

### Weather tool not working
- Check your `OPENWEATHERMAP_API_KEY` in `.env`
- Free keys can take ~10 minutes to activate after signup

### Web search returning limited results
- DuckDuckGo and Wikipedia are used as free fallbacks
- For richer results, integrate a paid API like SerpAPI or Google Custom Search

### Persona not switching
- Intent classification runs locally — check that `transformers` is installed
- You can always set it manually: `persona expert`

### `Import 'jinja2' could not be resolved`
```bash
pip install jinja2
```

## 🤝 Contributing

Feel free to add new personas, tools, or improve the RAG pipeline.

## 📄 License

This project is open source. Feel free to use and modify as needed.

---

> **Security:** Keep your `.env` file secret. Never commit it to version control.

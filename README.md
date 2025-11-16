# Cooking Agent - Local LLM Version (Ollama)

## Project Structure
```
cooking-agent/
├── cooking_agent.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env
```

---

## File 1: cooking_agent.py

```python
"""
Cooking Agent with LangGraph, PostgreSQL Memory, and Local LLM (Ollama)
"""

import os
from typing import Annotated, TypedDict, Sequence
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
import psycopg
import time


# Define the state structure
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], "The messages in the conversation"]
    user_preferences: Annotated[dict, "User cooking preferences and dietary restrictions"]


# Initialize Local LLM (Ollama)
def get_llm():
    """
    Initialize Ollama LLM
    Recommended models:
    - llama3.2:3b (fast, good for cooking tasks)
    - mistral:7b (balanced)
    - llama3.1:8b (more capable)
    """
    ollama_host = os.getenv("OLLAMA_HOST", "http://ollama:11434")
    model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    
    return ChatOllama(
        base_url=ollama_host,
        model=model,
        temperature=0.7,
    )


# System prompt for cooking specialization
COOKING_SYSTEM_PROMPT = """You are a specialized cooking assistant with expertise in:
- Recipe recommendations based on ingredients, cuisine types, and dietary restrictions
- Cooking techniques and tips
- Ingredient substitutions
- Meal planning and preparation
- Food safety and storage
- Dietary accommodations (vegetarian, vegan, gluten-free, etc.)

Always provide helpful, accurate cooking advice. If you remember user preferences from previous conversations, use them to personalize your responses.
Be concise but thorough in your explanations."""


# Node functions
def cooking_agent_node(state: AgentState) -> AgentState:
    """Main agent node that processes messages and generates responses"""
    llm = get_llm()
    
    # Build context from previous messages
    messages = [SystemMessage(content=COOKING_SYSTEM_PROMPT)]
    
    # Add user preferences context if available
    if state.get("user_preferences"):
        prefs = state["user_preferences"]
        pref_str = ", ".join([f"{k}: {v}" for k, v in prefs.items()])
        messages.append(SystemMessage(content=f"User preferences: {pref_str}"))
    
    # Add conversation history
    messages.extend(state["messages"])
    
    # Get response from LLM
    response = llm.invoke(messages)
    
    # Update state with new message
    return {
        "messages": [response],
        "user_preferences": state.get("user_preferences", {})
    }


def extract_preferences_node(state: AgentState) -> AgentState:
    """Extract and update user preferences from the conversation"""
    llm = get_llm()
    
    # Get the last user message
    last_message = state["messages"][-1] if state["messages"] else None
    
    if last_message and isinstance(last_message, HumanMessage):
        # Ask LLM to extract preferences
        extraction_prompt = f"""Analyze this message and extract any cooking preferences, dietary restrictions, 
        or food-related information: "{last_message.content}"
        
        Return ONLY a JSON object with keys like: dietary_restrictions, favorite_cuisine, allergies, skill_level, etc.
        If no preferences found, return empty JSON object {{}}.
        Example: {{"dietary_restrictions": "vegetarian", "allergies": "nuts"}}
        """
        
        try:
            result = llm.invoke([HumanMessage(content=extraction_prompt)])
            # Simple parsing - in production, use structured output
            content = result.content.strip()
            
            # Try to find JSON in the response
            import json
            import re
            
            # Look for JSON object in the response
            json_match = re.search(r'\{[^{}]*\}', content)
            if json_match:
                json_str = json_match.group(0)
                new_prefs = json.loads(json_str)
                current_prefs = state.get("user_preferences", {})
                current_prefs.update(new_prefs)
                return {"user_preferences": current_prefs}
        except Exception as e:
            print(f"Debug - Preference extraction failed: {e}")
            pass
    
    return {"user_preferences": state.get("user_preferences", {})}


# Build the graph
def create_cooking_agent_graph():
    """Create the LangGraph workflow"""
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("extract_preferences", extract_preferences_node)
    workflow.add_node("cooking_agent", cooking_agent_node)
    
    # Define edges
    workflow.set_entry_point("extract_preferences")
    workflow.add_edge("extract_preferences", "cooking_agent")
    workflow.add_edge("cooking_agent", END)
    
    return workflow


def get_postgres_connection_string():
    """Build PostgreSQL connection string from environment variables"""
    host = os.getenv("POSTGRES_HOST", "postgres")
    port = os.getenv("POSTGRES_PORT", "5432")
    database = os.getenv("POSTGRES_DB", "cooking_agent")
    user = os.getenv("POSTGRES_USER", "agent")
    password = os.getenv("POSTGRES_PASSWORD", "")
    
    return f"postgresql://{user}:{password}@{host}:{port}/{database}"


def wait_for_ollama():
    """Wait for Ollama service to be ready"""
    import requests
    ollama_host = os.getenv("OLLAMA_HOST", "http://ollama:11434")
    
    print("Waiting for Ollama service to be ready...")
    max_retries = 30
    for i in range(max_retries):
        try:
            response = requests.get(f"{ollama_host}/api/tags")
            if response.status_code == 200:
                print("✓ Ollama service is ready")
                return True
        except:
            pass
        time.sleep(2)
        print(f"  Waiting... ({i+1}/{max_retries})")
    
    print("❌ Failed to connect to Ollama")
    return False


def main():
    """Main function to run the cooking agent"""
    print("🍳 Cooking Agent with Local LLM 🍳")
    print("=" * 50)
    
    # Wait for Ollama to be ready
    if not wait_for_ollama():
        print("Please make sure Ollama service is running")
        return
    
    # Get PostgreSQL connection string
    connection_string = get_postgres_connection_string()
    
    print(f"Connecting to PostgreSQL...")
    
    try:
        # Create PostgreSQL connection
        conn = psycopg.connect(connection_string, autocommit=True)
        
        # Create checkpointer with PostgreSQL
        memory = PostgresSaver(conn)
        
        # Setup the database tables
        memory.setup()
        
        print(f"✓ Connected to PostgreSQL")
        
        # Create and compile the graph
        workflow = create_cooking_agent_graph()
        app = workflow.compile(checkpointer=memory)
        
        # Configuration for thread-based memory
        thread_id = "cooking_session_1"
        config = {"configurable": {"thread_id": thread_id}}
        
        model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        print(f"Using model: {model}")
        print(f"Thread ID: {thread_id}")
        print("\nType 'quit' to exit\n")
        
        # Conversation loop
        while True:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Happy cooking!")
                break
            
            if not user_input:
                continue
            
            # Create input state
            input_state = {
                "messages": [HumanMessage(content=user_input)],
                "user_preferences": {}
            }
            
            # Run the graph
            try:
                print("🤔 Thinking...", end="", flush=True)
                result = app.invoke(input_state, config)
                print("\r" + " " * 20 + "\r", end="")  # Clear "Thinking..."
                
                # Get the AI response
                if result["messages"]:
                    ai_message = result["messages"][-1]
                    print(f"\n🤖 Chef: {ai_message.content}\n")
                    
                    # Show preferences if any were extracted
                    if result.get("user_preferences"):
                        print(f"📝 Preferences noted: {result['user_preferences']}\n")
            
            except Exception as e:
                print(f"\r❌ Error: {e}\n")
        
        # Close connection
        conn.close()
        
    except Exception as e:
        print(f"❌ Failed to connect to PostgreSQL: {e}")
        print("Please make sure PostgreSQL is running and credentials are correct.")


if __name__ == "__main__":
    main()
```

---

## File 2: Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY cooking_agent.py .

# Run the application
CMD ["python", "cooking_agent.py"]
```

---

## File 3: requirements.txt

```
langgraph
langgraph-checkpoint
langgraph.checkpoint.postgres
langchain-ollama
psycopg[binary]
requests
```

---

## File 4: docker-compose.yml

```yaml
version: '3.8'

services:
  postgres:
    image: postgres:15-alpine
    container_name: cooking-postgres
    environment:
      - POSTGRES_USER=agent
      - POSTGRES_PASSWORD=agent_password
      - POSTGRES_DB=cooking_agent
    volumes:
      - postgres_data:/var/lib/postgresql/data
    ports:
      - "5432:5432"
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U agent -d cooking_agent"]
      interval: 5s
      timeout: 5s
      retries: 5

  ollama:
    image: ollama/ollama:latest
    container_name: cooking-ollama
    volumes:
      - ollama_data:/root/.ollama
    ports:
      - "11434:11434"
    healthcheck:
      test: ["CMD", "ollama", "list"]
      interval: 10s
      timeout: 5s
      retries: 5

  ollama-setup:
    image: ollama/ollama:latest
    container_name: ollama-setup
    depends_on:
      ollama:
        condition: service_healthy
    volumes:
      - ollama_data:/root/.ollama
    entrypoint: /bin/sh
    command:
      - -c
      - |
        echo "Pulling model llama3.2:3b..."
        ollama pull llama3.2:3b
        echo "Model ready!"
    restart: "no"

  cooking-agent:
    build: .
    container_name: cooking-agent
    environment:
      - OLLAMA_HOST=http://ollama:11434
      - OLLAMA_MODEL=llama3.2:3b
      - POSTGRES_HOST=postgres
      - POSTGRES_PORT=5432
      - POSTGRES_DB=cooking_agent
      - POSTGRES_USER=agent
      - POSTGRES_PASSWORD=agent_password
    depends_on:
      postgres:
        condition: service_healthy
      ollama:
        condition: service_healthy
      ollama-setup:
        condition: service_completed_successfully
    stdin_open: true
    tty: true

volumes:
  postgres_data:
  ollama_data:
```

---

## File 5: .env

```
# PostgreSQL settings
POSTGRES_USER=agent
POSTGRES_PASSWORD=agent_password
POSTGRES_DB=cooking_agent

# Ollama settings
OLLAMA_MODEL=llama3.2:3b
# Alternative models:
# OLLAMA_MODEL=mistral:7b
# OLLAMA_MODEL=llama3.1:8b
```

---

## 🚀 Setup Instructions

### Step 1: Clean up previous setup

```bash
docker-compose down -v
docker rmi cooking-agent
```

### Step 2: Update all files with new content

Replace your existing files with the versions above.

### Step 3: Start services (this will download the model)

```bash
# Start all services - this will take a few minutes for first run
# as it downloads the Ollama model (~2GB for llama3.2:3b)
docker-compose up --build

# Monitor the download progress
docker-compose logs -f ollama-setup
```

### Step 4: Once model is downloaded, interact with agent

```bash
# Attach to the cooking agent
docker attach cooking-agent

# Or run interactively
docker-compose run --rm cooking-agent
```

---

## 🤖 Available Local Models

You can change the model by editing `OLLAMA_MODEL` in docker-compose.yml:

| Model | Size | Speed | Quality | Best For |
|-------|------|-------|---------|----------|
| `llama3.2:3b` | ~2GB | Fast | Good | Quick responses, testing |
| `llama3.2:1b` | ~1GB | Very Fast | Basic | Ultra-fast responses |
| `mistral:7b` | ~4GB | Medium | Better | Balanced performance |
| `llama3.1:8b` | ~4.7GB | Slower | Best | High-quality responses |
| `phi3:mini` | ~2GB | Fast | Good | Efficient, good reasoning |

### To change model:

```yaml
# In docker-compose.yml, change:
environment:
  - OLLAMA_MODEL=mistral:7b  # Change this line

# And in ollama-setup service:
command:
  - -c
  - |
    ollama pull mistral:7b  # Change this line
```

---

## 🧪 Testing

Try these queries:
```
You: I'm vegetarian. What's a good pasta recipe?
You: I have tomatoes and garlic. What can I make?
You: How do I make scrambled eggs?
You: What's a good substitute for butter?
You: quit
```

---

## 🔍 Verify Everything is Running

```bash
# Check all services
docker-compose ps

# Should show:
# cooking-agent    running
# cooking-postgres running
# cooking-ollama   running

# Test Ollama directly
curl http://localhost:11434/api/tags

# Check Ollama logs
docker-compose logs ollama

# Check agent logs
docker-compose logs cooking-agent
```

---

## ⚡ Performance Notes

**Local LLM vs Cloud API:**
- ✅ **Privacy**: All data stays local
- ✅ **No API costs**: Free to use
- ✅ **Offline capable**: Works without internet
- ⚠️ **Slower**: Responses take 2-10 seconds
- ⚠️ **Resource intensive**: Needs ~4GB RAM minimum
- ⚠️ **Quality**: Slightly lower than GPT-4/Gemini

**Recommended hardware:**
- Minimum: 8GB RAM
- Recommended: 16GB RAM + GPU
- For GPU support, use `ollama/ollama:latest-cuda` image

---

## 🛠️ Troubleshooting

### Model download is slow:
```bash
# Check download progress
docker-compose logs -f ollama-setup
```

### Out of memory errors:
```bash
# Use smaller model
OLLAMA_MODEL=llama3.2:1b

# Or increase Docker memory limit in Docker Desktop settings
```

### Ollama not responding:
```bash
# Restart Ollama service
docker-compose restart ollama

# Check if model is loaded
docker exec -it cooking-ollama ollama list
```

### Re-download model:
```bash
docker exec -it cooking-ollama ollama pull llama3.2:3b
```

---

## 🎯 Advantages of Local LLM

✅ **Complete privacy**: No data leaves your machine
✅ **No API costs**: Unlimited usage
✅ **No rate limits**: Use as much as you want
✅ **Offline capable**: Works without internet
✅ **Customizable**: Can fine-tune models for cooking
✅ **Consistent**: Same model version always

---

## 📊 First Run Timeline

1. `docker-compose up` - Start containers (30s)
2. Download model - llama3.2:3b (~2GB) (5-10 mins)
3. Load model into memory (30s)
4. Agent ready! ✓

Subsequent runs are instant as model is cached.

---

## ✅ Success Indicators

You'll see:
```
🍳 Cooking Agent with Local LLM 🍳
==================================================
Waiting for Ollama service to be ready...
✓ Ollama service is ready
Connecting to PostgreSQL...
✓ Connected to PostgreSQL
Using model: llama3.2:3b
Thread ID: cooking_session_1

Type 'quit' to exit

You:
```
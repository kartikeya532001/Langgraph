import uvicorn
from fastapi import FastAPI, Query
from contextlib import asynccontextmanager
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

# Internal Imports
from app.agentic_backend.tools.aws_pricing import get_aws_mcp_client
from app.agentic_backend.graph import build_graph

# --- MEMORY SETUP ---
# Memory yahan define hai taaki process restart na hone tak data rahe
memory = MemorySaver()

# Global state
mcp_client = None
runnable_graph = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global mcp_client, runnable_graph
    
    print("🚀 Initializing AWS Pricing MCP tools...")
    try:
        mcp_client = get_aws_mcp_client()
        tools = await mcp_client.get_tools()
        
        # 1. build_graph se uncompiled workflow lo
        workflow = build_graph(tools)
        
        # 2. Yahan compile karo checkpointer ke saath
        runnable_graph = workflow.compile(checkpointer=memory) 
        
        print("✅ AWS Tools and Graph Ready with Memory!")
    except Exception as e:
        print(f"❌ Startup Error: {e}")
        raise e
        
    yield
    print("Shutting down...")

app = FastAPI(title="Infra Agent V2", lifespan=lifespan)

@app.post("/ask")
async def ask_agent(query: str, thread_id: str = Query("default_thread")):
    global runnable_graph
    
    if not runnable_graph:
        return {"error": "Graph is not initialized."}

    # thread_id ab unique hai per user session
    config = {"configurable": {"thread_id": thread_id}}
    
    initial_state = {
        "messages": [HumanMessage(content=query)],
    }
    
    # LangGraph ab thread_id ke basis pe memory se history khud nikal lega
    result = await runnable_graph.ainvoke(initial_state, config)
    import pprint
    pprint.pprint(result)
    final_message = result["messages"][-1]
    
    return {"response": final_message.content}

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
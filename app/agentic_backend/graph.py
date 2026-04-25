from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from app.agentic_backend.state import AgentState
from app.agentic_backend.nodes.planner import planner_node
from app.agentic_backend.nodes.general import general_node
from app.agentic_backend.nodes.agent import PricingAgent

def build_graph(tools):
    workflow = StateGraph(AgentState)
    pricing_agent = PricingAgent(tools)
    
    # --- NODES ---
    workflow.add_node("planner", planner_node)
    workflow.add_node("agent", pricing_agent.call_node)
    workflow.add_node("tools", ToolNode(tools))
    workflow.add_node("general", general_node)
    # --- EDGES & ROUTING ---
    workflow.set_entry_point("planner")
    
    # FIX 1: Planner Router ko history-aware banao
    def planner_router(state: AgentState):
        plan = state.get("plan")
        messages = state.get("messages", [])
        
        # Agar naya plan detect hua
        if plan == "aws_pricing":
            return "aws_pricing"
        
        # SMART CHECK: Agar planner confuse hai par ye purani chat ka continuation hai
        # (Messages list check karo, agar 1 se zyada hai toh Agent ko chance do)
        # if len(messages) > 1:
        #     print("--- [Planner Router] Existing conversation detected, passing to Agent ---")
        #     return "aws_pricing"

        print(f"--- [Planner Router] No specific plan detected. ---")  
        return "general_query"

    workflow.add_conditional_edges(
        "planner",
        planner_router,
        {
            "aws_pricing": "agent",
            "general_query": "general"
        }
    )

    # FIX 2: Agent Router (Standard Tool/End logic)
    def agent_router(state: AgentState):
        last_msg = state["messages"][-1]
        
        # Agar model ne tool call karne ko bola hai
        if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
            return "tools"
        
        # Warna summary de kar ruk jao
        return END

    workflow.add_conditional_edges(
        "agent",
        agent_router,
        {
            "tools": "tools",
            END: END
        }
    )
    
    # Tool se wapas Agent pe jao summary ke liye
    workflow.add_edge("tools", "agent")
    workflow.add_edge("general", END)

    
    return workflow
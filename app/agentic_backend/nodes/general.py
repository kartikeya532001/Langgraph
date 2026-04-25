from langchain_core.messages import AIMessage
from app.agentic_backend.state import AgentState

async def general_node(state: AgentState):
    """
    Handles queries that are not related to AWS Pricing or Infrastructure.
    """
    msg = (
        "I am an AWS Infrastructure & Pricing Strategist. I didn't recognize any "
        "AWS resources or pricing-related intent in your query.\n\n"
        "Kindly ask something related to AWS services (e.g., EC2, NAT Gateway, S3) "
        "to get precise pricing details."
    )
    
    print("--- [General Node] Responding to non-AWS query ---")
    
    # Message list mein AIMessage append kar rahe hain
    return {"messages": [AIMessage(content=msg)]}
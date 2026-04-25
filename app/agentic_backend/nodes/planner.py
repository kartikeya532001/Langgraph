from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from app.core.config import settings

# Planner ko tools bind karne ki zaroorat nahi hai. 
# Iska kaam sirf decision lena hai.
planner_llm = ChatGoogleGenerativeAI(
    model=settings.MODEL_NAME, 
    google_api_key=settings.API_KEY,
    temperature=0
)

async def planner_node(state):
    messages = state["messages"]
    # User ki aakhri query uthao
    user_query = messages[-1].content

    system_instruction = SystemMessage(content="""
        Analyze the user query. Your task is to categorize it into one of two plans:
        1. 'aws_pricing': If the query mentions ANY AWS resource (EC2, S3, NAT, EKS, ALB, etc.), 
           instance types (t3.medium, m5.large, etc.), regions (us-east-1, ap-south-1, etc.), 
           or pricing/cost/bill keywords.
        2. 'general_query': For greetings (hi, hello), general tech help, or non-AWS questions.
        
        Respond with ONLY the plan name: 'aws_pricing' or 'general_query'.
    """)

    # Simple invoke without tools
    response = await planner_llm.ainvoke([system_instruction, HumanMessage(content=user_query)])
    
    # Clean the response content
    plan = response.content.strip().lower()

    # Double check for unexpected output
    if "aws_pricing" in plan:
        plan = "aws_pricing"
    elif "general_query" in plan:
        plan = "general_query"
    else:
        plan = "general_query"

    print(f"--- [Planner] Detected Plan: {plan} ---")
    return {"plan": plan}
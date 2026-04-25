import logging
import re
from langchain_core.messages import SystemMessage, ToolMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from app.core.config import settings

logger = logging.getLogger(__name__)

class PricingAgent:
    def __init__(self, tools):
        self.llm = ChatGoogleGenerativeAI(
            model=settings.MODEL_NAME, 
            google_api_key=settings.API_KEY,
            temperature=0
        ).bind_tools(tools)
        
        self.system_prompt = SystemMessage(content="""You are an AWS Pricing Expert. Follow this process EXACTLY:

**STEP 1 - DISCOVER SERVICE CODES:**
When asked about ANY AWS service pricing, FIRST call `get_pricing_service_codes()` with NO filter to get the complete list of valid service codes.

**STEP 2 - MATCH THE SERVICE:**
From the returned list, identify which service code matches the user's request:
- EKS → look for "AmazonEKS"
- EC2 → look for "AmazonEC2"
- RDS → look for "AmazonRDS"
- S3 → look for "AmazonS3"
- Lambda → look for "AWSLambda"

**STEP 3 - GET ATTRIBUTES (if needed):**
Once you have the correct service code, call `get_pricing_attributes` with that exact code to understand what filters are available (like region, instance type, etc.).

**STEP 4 - GET PRICING:**
Call `get_products` or the appropriate pricing tool with the correct service code and filters.
            
**STEP 5 - GROUP MULTI-DIMENSIONAL COSTS:**
AWS services often have multiple cost components (e.g., NAT Gateway has both Hourly and Data Processing charges). 
- Scan the pricing results for different `productFamily` or `groupDescription`.
- Do not pick just one; GROUP all unique cost components found for that resource.
- Present them clearly as Fixed (Hourly/Monthly) and Variable (Usage-based) costs.

**CRITICAL RULES:**
- Service codes are technical IDs like "AmazonEC2", "AmazonRDS" - NOT human names
- NEVER guess service codes. Always discover them first.
- If user asks about multiple services, handle them one by one
- If you need info (like region), ASK the user clearly
- Keep final responses clean - just the price info, no metadata
- If info like 'AMI' or 'Operating System' is missing, ASK before listing multiple prices.

**ASKING FOR CLARIFICATION:**
If the query is ambiguous or missing required info (like region for region-specific pricing), respond with a clear question like:
"Which AWS region do you need pricing for? (e.g., us-east-1, eu-west-1)"
""")

    def _clean_output(self, text: str) -> str:
        """Remove Gemini artifacts and metadata from response."""
        if not isinstance(text, str):
            text = str(text)
        # Remove signature blocks
        text = re.sub(r"'extras':\s*\{[^}]*\}", "", text, flags=re.DOTALL)
        text = re.sub(r"'signature':\s*'[^']*'", "", text)
        text = re.sub(r",\s*,", ",", text)  # Clean double commas
        text = re.sub(r"^\s*['\"]|['\"]\s*$", "", text)  # Strip outer quotes
        return text.strip(" {}'\"[]\n,")

    async def call_node(self, state: dict) -> dict:
        messages = state["messages"]
        last_message = messages[-1]

        # If tool returned results, decide next action
        if isinstance(last_message, ToolMessage):
            content = str(last_message.content)
            
            # Tool failed - guide the agent to try without filter
            if "no_matches_found" in content.lower():
                guidance = HumanMessage(content=(
                    "The filter didn't match. Call `get_pricing_service_codes()` "
                    "WITHOUT any filter to see all available service codes, "
                    "then find the correct one from that list."
                ))
                response = await self.llm.ainvoke(
                    [self.system_prompt] + messages + [guidance]
                )
                return {"messages": [response]}
            
            # Tool succeeded - continue processing or summarize
            response = await self.llm.ainvoke([self.system_prompt] + messages)
            response.content = self._clean_output(response.content)
            return {"messages": [response]}

        # Initial request or follow-up
        response = await self.llm.ainvoke([self.system_prompt] + messages)
        return {"messages": [response]}

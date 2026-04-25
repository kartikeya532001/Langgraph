import os
import sys
from langchain_mcp_adapters.client import MultiServerMCPClient
from app.core.config import settings

def get_aws_mcp_client() -> MultiServerMCPClient:
    python_executable = sys.executable 
    
    return MultiServerMCPClient(
        connections={
            "aws_pricing": {
                # Hum seedha server module ko call karenge jo pricing server logic hold karta hai
                "command": python_executable,
                "args": ["-m", "awslabs.aws_pricing_mcp_server.server"], 
                "env": {
                    "AWS_ACCESS_KEY_ID": settings.AWS_ACCESS_KEY_ID,
                    "AWS_SECRET_ACCESS_KEY": settings.AWS_SECRET_ACCESS_KEY,
                    "AWS_REGION": settings.AWS_REGION,
                    "PATH": os.environ.get("PATH", "")
                },
                "transport": "stdio",
            }
        }
    )
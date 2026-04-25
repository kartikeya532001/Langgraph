import os
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    AWS_ACCESS_KEY_ID: str = os.getenv("AWS_ACCESS_KEY_ID")
    AWS_SECRET_ACCESS_KEY: str = os.getenv("AWS_SECRET_ACCESS_KEY")
    AWS_REGION: str = os.getenv("AWS_REGION", "us-east-1")
    MODEL_NAME: str = os.getenv("MODEL_NAME", "gemini-2.5-flash")
    API_KEY: str = os.getenv("API_KEY")
    openai_api_base: str = os.getenv("openai_api_base", "https://api.groq.com/openai/v1")

settings = Settings()
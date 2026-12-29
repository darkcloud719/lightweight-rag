from typing import Any

from agent_framework import Agent
from agent_framework.azure import AgentFunctionApp
from agent_framework.foundry import FoundryChatClient
from azure.identity import AzureCliCredential

from dotenv import load_dotenv
import os

load_dotenv()

AZURE_OPENAI_API_ENDPOINT = os.getenv("AZURE_OPENAI_API_ENDPOINT")
AZURE_OPENAI_API_DEPLOYMENT = os.getenv("AZURE_OPENAI_API_DEPLOYMENT")

print(AZURE_OPENAI_API_ENDPOINT, AZURE_OPENAI_API_DEPLOYMENT)


def _create_agent() -> Agent:
    """Create a hosted agent backed by Azure OpenAI."""
    return Agent(
        client=FoundryChatClient(
            project_endpoint=AZURE_OPENAI_API_ENDPOINT,
            model=AZURE_OPENAI_API_DEPLOYMENT,
            credential=AzureCliCredential()
        ),
        name="HostedAgent",
        instructions="You are a helpful assistant hosted in Azure Functions."
    )

app = AgentFunctionApp(agents=[_create_agent()], enable_health_check=True, max_poll_retries=50)

if __name__ == "__main__":
    print("start the Functions host with: func start")
    print("Then call: POST /api/agents/HostedAgent/run")
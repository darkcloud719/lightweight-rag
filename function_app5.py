import azure.functions as func
import logging, os, json
import re
import urllib.parse
import uuid
import tiktoken
from typing import Annotated

from typing import List, Optional
from pydantic import BaseModel, ValidationError, Field
from dotenv import load_dotenv
from datetime import datetime
from azure.storage.blob import BlobServiceClient
from collections import OrderedDict
from openai import AzureOpenAI
from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential
from zoneinfo import ZoneInfo


# # from agent_framework import Agent, tool
# # from agent_framework.foundry import FoundryChatClient
from azure.identity import AzureCliCredential, DefaultAzureCredential
# # from azure.servicebus import ServiceBusClient, ServiceBusMessage

from azure.search.documents.models import QueryType, QueryCaptionType, QueryCaptionResult, QueryAnswerType, QueryAnswerResult, VectorizedQuery, VectorizableTextQuery, VectorFilterMode
from azure.search.documents.indexes.models import (
    SearchIndexerDataContainer,
    SearchIndex,
    SimpleField,
    SearchFieldDataType,
    EntityRecognitionSkill,
    SentimentSkill,
    InputFieldMappingEntry,
    OutputFieldMappingEntry,
    SearchIndexerSkillset,
    SearchableField,
    IndexingParameters,
    SearchIndexerDataSourceConnection,
    IndexingParametersConfiguration,
    IndexingSchedule,
    CorsOptions,
    SearchIndexer,
    FieldMapping,
    ScoringProfile,
    ComplexField,
    ImageAnalysisSkill,
    OcrSkill,
    VisualFeature,
    TextWeights,
    SearchField,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    VectorSearch,
    VectorSearchAlgorithmConfiguration,
    VectorSearchProfile,
    HnswAlgorithmConfiguration,
    AzureOpenAIVectorizer,
    AzureOpenAIVectorizerParameters,
    WebApiSkill
)

load_dotenv()

AZURE_OPENAI_API_ENDPOINT = os.getenv("AZURE_OPENAI_API_ENDPOINT")
AZURE_OPENAI_API_DEPLOYMENT = os.getenv("AZURE_OPENAI_API_DEPLOYMENT")

AZURE_STORAGE_CONNECTION_STRING = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
AZURE_STORAGE_CONTAINER_NAME = "testcontainer"
AZURE_STORAGE_CONTAINER_PROCESSED_NAME = "processedcontainer"

AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_API_ENDPOINT = os.getenv("AZURE_OPENAI_API_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")
AZURE_OPENAI_API_EMBEDDING_ENDPOINT = os.getenv("AZURE_OPENAI_API_EMBEDDING_ENDPOINT")
AZURE_OPENAI_EMBEDDING_MODEL = os.getenv("AZURE_OPENAI_EMBEDDING_MODEL")

AZURE_AI_SEARCH_API_KEY = os.getenv("AZURE_AI_SEARCH_API_KEY")
AZURE_AI_SEARCH_API_ENDPOINT = os.getenv("AZURE_AI_SEARCH_API_ENDPOINT")
AZURE_AI_SEARCH_INDEX_NAME = "azure-ai-search-vector-index2"

service_endpoint = AZURE_AI_SEARCH_API_ENDPOINT
key = AZURE_AI_SEARCH_API_KEY
index_vector_name = AZURE_AI_SEARCH_INDEX_NAME


SERVICEBUS_CONNECTION_STRING = os.getenv("SERVICEBUS_CONNECTION_STRING")

client_embeddings = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_API_EMBEDDING_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION
)

enc = tiktoken.get_encoding("cl100k_base")



class MessageRequest(BaseModel):
    message: str

class RetrievedDocument(BaseModel):
    id: str = Field(description="Unique document ID.")
    filename: Optional[str] = Field(default=None, description="Source file name.")
    chunk_id: Optional[int] = Field(default=None, description="Chunk ID if the document is split into multiple parts.")
    url: Optional[str] = Field(default=None, description="Source document URL.")
    timestamp: Optional[str] = Field(default=None, description="Document timestamp.")
    content: Optional[str] = Field(default=None, description="Text content of the document chunk.")
    # contentVector: Optional[List[float]] = Field(default=None, description="Content embedding vector.")
    score: Optional[float] = Field(default=None, description="Search relevance score.")

app = func.FunctionApp(http_auth_level=func.AuthLevel.ANONYMOUS)

@app.route(route="http_trigger")
def http_trigger(req: func.HttpRequest) -> func.HttpResponse:
    logging.info('Python HTTP trigger function processed a request.')

    name = req.params.get('name')
    if not name:
        try:
            req_body = req.get_json()
        except ValueError:
            pass
        else:
            name = req_body.get('name')

    if name:
        return func.HttpResponse(f"Hello, {name}. This HTTP triggered function executed successfully.")
    else:
        return func.HttpResponse(
             "This HTTP triggered function executed successfully. Pass a name in the query string or in the request body for a personalized response.",
             status_code=200
        )
    
# @app.route(route="image_cracking", methods=["POST"])
# async def image_cracking(req: func.HttpRequest) -> func.HttpResponse:
#     logging.info("Image cracking function processed a request.")

#     try:
#         req_body = req.get_json()
#         logging.info(f"[image_cracking] Received request body: {req_body}")

#         values = req_body.get("values", [])

#         data = values[0].get("data", {}) if values else {}

#         results = {}
#         results["values"] = []
    
#     except Exception as e:
#         logging.exception("Failed to process image cracking request.")
#         return func.HttpResponse(
#             body=str(e),
#             status_code=400
#         )
import azure.functions as func
import logging, os, json
import re
import urllib.parse
import uuid
import tiktoken
import pydantic
from typing import Annotated, List, Optional
from pydantic import BaseModel, ValidationError, Field
from dotenv import load_dotenv
from datetime import datetime
from azure.storage.blob import BlobServiceClient
from collections import OrderedDict
from openai import AzureOpenAI
from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential
from zoneinfo import ZoneInfo

from agent_framework import Agent, tool
from agent_framework.foundry import FoundryChatClient
from azure.identity import AzureCliCredential, DefaultAzureCredential

from azure.search.documents.models import QueryType, QueryCaptionType, QueryCaptionResult, QueryAnswerResult, VectorizedQuery, VectorizableTextQuery, VectorFilterMode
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

SERVICE_CONNECTION_STRING = os.getenv("SERVICEBUS_CONNECTION_STRING")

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
    chunk_id: Optional[str] = Field(default=None, description="Chunk ID if the document is split into multiple chunks.")
    url: Optional[str] = Field(default=None, description="Source document URL.")
    timestamp: Optional[str] = Field(default=None, description="Document timestamp.")
    content: Optional[str] = Field(default=None, description="Text content of the document chunk.")
    score: Optional[float] = Field(default=None, description="Search relevance score.")

@tool(approval_mode="never_require")
def retrieve_knowledge(
    query: Annotated[str, Field(description="Search the knowledge base for relevant documents based on the provided query.")],
) -> list[RetrievedDocument]:
    """Tool function to retrieve knowledge from Azure AI Search based on a query."""
    try:
        print(f"Retrieving knowledge for query: {query} #")
        logging.warning(f"Retrieving knowledge for query: {query}")

        with SearchClient(service_endpoint, index_vector_name, AzureKeyCredential(key)) as search_client:
            results = search_client.search(
                search_text=query,
                query_type=QueryType.SEMANTIC,
                semantic_configuration_name="my-semantic-config",
                include_total_count=True,
                top=2,
                select=[
                    "id",
                    "filename",
                    "chunk_id",
                    "url",
                    "timestamp",
                    "content"
                ],
            )

            retrieved_documents: List[RetrievedDocument] = []

            for result in results:
                document = RetrievedDocument(
                    id=str(result.get("id","")),
                    filename=result.get("filename", ""),
                    chunk_id=result.get("chunk_id", None),
                    url=result.get("url", ""),
                    timestamp=result.get("timestamp", ""),
                    content=result.get("content", ""),
                    score=result.get("@search.score", 0.0)
                )

                retrieved_documents.append(document)

                print(
                    f"Retrieved document - "
                    f"filename: {document.filename}, "
                    f"chunk_id: {document.chunk_id}, "
                    f"score: {document.score}, "
                    f"content_length: {len(document.content) if document.content else 0}, "
                    f"content: {document.content} #"
                )
                logging.warning(
                    f"Retrieved document - "
                    f"filename: {document.filename}, "
                    f"chunk_id: {document.chunk_id}, "
                    f"score: {document.score}, "
                    f"content_length: {len(document.content) if document.content else 0}, "
                    f"content: {document.content} #"
                )

            print(f"Search returned {len(retrieved_documents)} documents out of {results.get_count()} total matches. #")
            logging.warning(f"Search returned {len(retrieved_documents)} documents out of {results.get_count()} total matches.")


            print(f"Retrieved documents: {retrieved_documents} type:{type(retrieved_documents)} #")
            logging.warning(f"Retrieved docuements: {retrieved_documents} type: {type(retrieved_documents)}")

            return retrieved_documents

    except Exception as e:
        logging.exeption(f"Failed to retrieve knowledge from Azure AI Search: {str(e)}")
        print(f"Failed to retrieve knowledge from Azure AI Search: {str(e)} #")
        return []




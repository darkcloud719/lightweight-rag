import azure.functions as func
import logging, os, json
import re
import urllib.parse
import uuid
import tiktoken
from typing import Annotated

from typing import List, Optional
from pydantic import BaseModel, ValidationError, Field
import pydantic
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

from azure.search.documents.models import QueryType, QueryCaptionType, QueryCaptionResult, QueryAnswerType, QueryAnswerResult, VectorizedQuery, VectorizableTextQuery, VectorFilterMode
from azure.search.documents.indexes.models import (
    SearchIndexerDataContainer,
    SearchIndex,
    SimpleField,
    SearchFieldDataType,
    EntityRecognitionSkillV3,
    SentimentSkillV3,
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
AZURE_OPENAI_API_VERSION  = os.getenv("AZURE_OPENAI_API_VERSION")
AZURE_OPENAI_API_EMBEDDING_ENDPOINT = os.getenv("AZURE_OPENAI_API_EMBEDDING_ENDPOINT")
AZURE_OPENAI_API_EMBEDDING_MODEL = os.getenv("AZURE_OPENAI_API_EMBEDDING_MODEL")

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
    message: str = Field(..., description="The message to be processed.")

class RetrievedDocument(BaseModel):
    id: str = Field(..., description="The unique identifier of the document.")
    filename: Optional[str] = Field(default=None, description="Source file name.")
    chunk_id: Optional[str] = Field(default=None, description="Chunk ID if the document is split into multiple chunks.")
    url: Optional[str] = Field(default=None, description="Source document URL.")
    timestamp: Optional[str] = Field(default=None, description="Document timestamp.")
    content: Optional[str] = Field(default=None, description="Text content of the document chunk.")
    score: Optional[float] = Field(default=None, description="Relevance score of the document chunk.")


def normalize_text(text:str) -> str:

    if not text:
        return ""

    text = text.replace("\n", "")

    text = re.sub(r"\s+", " ", text)

    return text.strip()

def reorder_json(data: dict) -> dict:
    new_data = OrderedDict()

    if "id" in data:
        new_data["id"] = data["id"]

    for k, v in data.items():
        if k not in ("id", "text"):
            new_data[k] = v

    if "text" in data:
        new_data["text"] = data["text"]

    return new_data


def upload_to_blob(data: dict):

    try:
        connection_str = AZURE_STORAGE_CONNECTION_STRING
        container_name = AZURE_STORAGE_CONTAINER_PROCESSED_NAME

        blob_service_client = BlobServiceClient.from_connection_string(connection_str)
        container_client = blob_service_client.get_container_client(container_name)

        try:
            container_client.create_container()
        except Exception as e:
            logging.error(f"Container '{container_name}' may already exist or could not be created: {e}")
            pass

        filename = data.get("filename", "")
        filename = re.sub(r'[^\w\-_\. ]', '_', filename)
        filename_no_ext = re.sub(r'\.[^.]+$','',filename)

        ret_dict = reorder_json(data)

        blob_name = f"{filename_no_ext}.json"

        blob_client = container_client.get_blob_client(blob_name)
        blob_client.upload_blob(json.dumps(ret_dict, ensure_ascii=False, indent=4), overwrite=True)
        logging.info(f"Result uploaded to blob storage with name: {blob_name}")

    except Exception as e:
        logging.error(f"Error uploading to blob storage: {e}")


def extract_blob_name_from_url(url:str) -> str:
    """
    https://<storage_account>.blob.core.windows.net/<container_name>/<blob_name>
    """

    try:
        return url.split("/")[-1]
    except Exception as e:
        logging.error(f"Failed to extract blob name from URL '{url}': {e}")
        return None

def download_blob_json(blob_name: str):

    try:
        blob_service_client = BlobServiceClient.from_connection_string(AZURE_STORAGE_CONNECTION_STRING)

        blob_client = blob_service_client.get_blob_client(
            container=AZURE_STORAGE_CONTAINER_NAME,
            blob=blob_name
        )

        content = blob_client.download_blob().readall()

        logging.info(f"Downloaded blob content: {json.loads(content)}")

        return json.loads(content)

    except Exception as e:
        logging.exception(f"Failed to download blob '{blob_name}': {str(e)}")
        return None

def chunk_text(object_dict: dict, max_tokens: int = 500, overlap_tokens: int = 100) -> List[object]:
    try:
        logging.info(f"Chunking text for object: {object_dict}")
        text = object_dict.get("text", "")
        tokens = enc.encode(text)
        chunks_objects = []

        start = 0

        while start < len(tokens):
            end = start + max_tokens
            chunk = enc.decode(tokens[start:end])
            object_chunk = object_dict.copy()
            object_chunk["text"] = chunk
            chunks_objects.append(object_chunk)
            start = end - overlap_tokens
        return chunks_objects

    except Exception as e:
        logging.exception(f"Failed to chunk text: {str(e)}")

def get_embedding(text: str) -> List[float]:

    try:
        logging.info(f"Getting embedding for text of length {len(text)}")
        response = client_embeddings.embeddings.create(
            model=AZURE_OPENAI_API_EMBEDDING_MODEL,
            input=text
        )
        return response.data[0].embedding
    except Exception as e:
        logging.exception(f"Failed to get embedding for text: {str(e)}")
        return None

def  upload_documents_to_search(documents: list):
    try:
        logging.info(f"Uploading {len(documents)} documents to Azure AI Search index: {index_vector_name}")
        logging.info(f"documents: {documents}")
        logging.info(f"service_endpoint: {service_endpoint}, index_vector_name: {index_vector_name}, key: {key}")

        with SearchClient(endpoint=service_endpoint, index_name=index_vector_name, credential=AzureKeyCredential(key)) as search_client:
            result = search_client.upload_documents(
                documents=documents
            )

            success_count = sum(1 for r in result if r.succeeded)

            logging.info(f"Uploaded {success_count} documents to Azure AI Search index successfully.")

    except Exception as e:
        logging.exception(f"Failed to upload documents to Azure AI Search index: {str(e)}")
        

def process_document_to_search(object_dict: dict):
    try:

        logging.info(f"Processing document for search indexing: {object_dict}")

        chunks_objects = chunk_text(
            object_dict,
            max_tokens=500,
            overlap_tokens=100
        )

        logging.info(f"Total chunks: {len(chunks_objects)}")

        documents = []

        for idx, chunk_object in enumerate(chunks_objects):

            embedding = get_embedding(chunk_object.get("text", ""))

            if embedding is None:
                continue

            documents.append(
                {
                    "id": str(uuid.uuid4()),
                    "filename": chunk_object.get("filename", ""),
                    "chunk_id": idx,
                    "url": chunk_object.get("url", ""),
                    "timestamp": datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S"),
                    "content": chunk_object.get("text", ""),
                    "contentVector": embedding
                }
            )

        logging.info(f"Prepared {len(documents)} documents for upload to search index.")

        if documents:
            logging.info(f"Uploading documents to Azure AI Search index")
            upload_documents_to_search(documents)

    except Exception as e:
        logging.exception(f"Failed to process document for search indexing : {str(e)}")




app = func.FunctionApp(http_auth_level=func.AuthLevel.ANONYMOUS)

@app.route(route="pdf_cracking", methods=["POST"])
async def pdf_cracking(req: func.HttpRequest) -> func.HttpResponse:
    logging.info('PDF cracking function processed a request.')

    try:
        req_body = req.get_json()
        logging.info(f"Received request body: {req_body}")

        values = req_body.get("values", [])
        data = values[0].get("data", {}) if values else {}

        results = {}
        results["values"] = []

        logging.info(f"Processing {len(values)} records")

        for item in values:
            record_id = item.get("recordId")
            data = item.get("data", {})

            raw_text = data.get("text", "")

            logging.info(f"recordId: {record_id}, raw_len={len(raw_text)}")

            cleaned_text = normalize_text(raw_text)

            results["values"].append({
                "recordId": record_id,
                "data": {
                    "text": cleaned_text,
                    "filename": data.get("filename", ""),
                    "url": data.get("url", "")
                }
            })

            data["text"] = cleaned_text
            upload_to_blob(data)

        logging.info(f"result: {results}")

        results_json = json.dumps(results, ensure_ascii=False)


        logging.info("===== RESPONSE =====")
        logging.info(results_json[:1000])

        return func.HttpResponse(
            body=results_json,
            status_code=200,
            mimetype="application/json"
        )

    except Exception as e:
        logging.exception("Failed to process PDF cracking request.")
        return func.HttpResponse(
            body=str(e),
            status_code=400
        )

def servicebus_pdf_embedding(azservicebus: func.ServiceBusMessage):
    logging.info("Service Bus queue trigger function processed a message.")

    try:
        msg_dict = json.loads(azservicebus.get_body().decode('utf-8'))
        logging.info(f"Recevied message: {msg_dict}")

        blob_url = msg_dict.get("data", {}).get("url", "")

        blob_name = extract_blob_name_from_url(blob_url)

        logging.info(f"Extracted blob name: {blob_name}")

        json_data = download_blob_json(blob_name)

        if not json_data:
            raise Exception(
                f"Unable to download blob: {blob_name}"
            )

        logging.info(f"Starting chunk + embedding")

        process_document_to_search(json_data)

    except Exception as e:
        logging.exception(f"Failed to parse Service Bus message: {str(e)}")

    



        




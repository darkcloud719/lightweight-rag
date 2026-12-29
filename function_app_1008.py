import base64

import azure.functions as func
import logging, os, json
import re
import urllib.parse
import uuid
import tiktoken
from typing import Annotated
from pathlib import Path
import mimetypes
from typing import List, Optional
from pydantic import BaseModel, ValidationError, Field
import pydantic
from dotenv import load_dotenv
from datetime import datetime
from azure.storage.blob import BlobServiceClient, ContentSettings
from collections import OrderedDict
from openai import AzureOpenAI, APITimeoutError, APIConnectionError, RateLimitError, InternalServerError
from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import ResourceExistsError
from zoneinfo import ZoneInfo

from agent_framework import Agent, tool
from agent_framework.foundry import FoundryChatClient
from azure.identity import AzureCliCredential, DefaultAzureCredential
from tenacity import retry, stop_after_attempt, retry_if_exception_type, wait_fixed, wait_exponential, before_sleep_log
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

AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")
AZURE_OPENAI_CHAT_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME")

AZURE_OPENAI_EMBEDDING_ENDPOINT = os.getenv("AZURE_OPENAI_EMBEDDING_ENDPOINT")
AZURE_OPENAI_EMBEDDING_API_KEY = os.getenv("AZURE_OPENAI_EMBEDDING_API_KEY")
AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME")

AZURE_STORAGE_CONNECTION_STRING = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
AZURE_STORAGE_SOURCE_CONTAINER_NAME = os.getenv("AZURE_STORAGE_SOURCE_CONTAINER_NAME")
AZURE_STORAGE_PROCESSED_CONTAINER_NAME = os.getenv("AZURE_STORAGE_PROCESSED_CONTAINER_NAME")

AZURE_AI_SEARCH_ENDPOINT = os.getenv("AZURE_AI_SEARCH_ENDPOINT")
AZURE_AI_SEARCH_API_KEY = os.getenv("AZURE_AI_SEARCH_API_KEY")
AZURE_AI_SEARCH_INDEX_NAME = os.getenv("AZURE_AI_SEARCH_INDEX_NAME")
AZURE_AI_SEARCH_VECTOR_INDEX_NAME = os.getenv("AZURE_AI_SEARCH_VECTOR_INDEX_NAME")

SERVICE_CONNECTION_STRING = os.getenv("SERVICE_CONNECTION_STRING")

service_endpoint = AZURE_AI_SEARCH_ENDPOINT
api_key = AZURE_AI_SEARCH_API_KEY
index_vector_name = AZURE_AI_SEARCH_VECTOR_INDEX_NAME

client_embeddings = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_EMBEDDING_ENDPOINT,
    api_key=AZURE_OPENAI_EMBEDDING_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION
)

client_chat = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION
)

enc = tiktoken.get_encoding("cl100k_base")

SUPPORTED_DOCUMENT_IMAGE_TYPES = {
    # PDF
    "application/pdf",

    # Word
    "application/msword",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.ms-word.document.macroenabled.12",

    # PowerPoint
    "application/vnd.ms-powerpoint",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/vnd.ms-powerpoint.presentation.macroenabled.12",
}

class MessageRequest(BaseModel):
    message: str

class RetrieveDocument(BaseModel):
    id: str = Field(..., description="The ID of the document")
    filename: str = Field(..., description="The filename of the document")
    filetype: str = Field(..., description="The file type of the document")
    chunk_id: str = Field(..., description="The chunk ID of the document")
    url: str = Field(..., description="The URL of the document")
    timestamp: str = Field(..., description="The timestamp of the document")
    content: str = Field(..., description="The content of the document")
    # image_description: str = Field(..., description="The image description of the document")

def clean_text(text:str) -> str:

    if not text:
        return ""

    # remove excessive newlines
    text = re.sub(r"\n{2,}", "\n", text)
    # remove excessive spaces
    text = re.sub(r"[ \t]{2,}", " ", text)
    # remove standalone numbers surrounded by newlines
    text = re.sub(r"\n\d+\n", "\n", text)

    return text.strip()


def normalize_text(text:str) -> str:

    if not text:
        return ""

    text = text.replace("\n", "")

    text = re.sub(r"\s+", " ", text)

    return text.strip()

def chunk_text_object_by_tokens(object_dict: dict, max_tokens: int = 500, overlap_tokens: int = 100) -> List[dict]:
    try:
        logging.info(f"Chunking text for object: {object_dict}")
        text = object_dict.get("text", "")
        tokens = enc.encode(text)
        chunks_object = []

        start = 0
        while start < len(tokens):
            end = start + max_tokens
            chunk = enc.decode(tokens[start:end])
            object_chunk = object_dict.copy()
            object_chunk["text"] = chunk
            chunks_object.append(object_chunk)
            start = end - overlap_tokens
        return chunks_object
    except Exception as e:
        logging.exception(f"Error chunking text for object: {object_dict}")
        return []

def generate_text_embedding(text:str) -> List[float]:
    try:
        logging.info(f"Generating embedding for text of length {len(text)}")
        embedding = client_embeddings.get_embedding(
            model=AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME,
            input=text
        )
        return embedding.data[0].embedding
    except Exception as e:
        logging.exception(f"Failed to get embedding for text: {str(e)}")
        return []

def upload_document_to_search(documents: List):
    try:
        logging.info(f"Uploading filename `{documents[0].get('filename', '')}, total documents: {len(documents)} to Azure AI Search Vector Index: `{index_vector_name}`")
        logging.info(f"documents: {documents}")
        logging.info(f"service_endpoint: `{service_endpoint}`, index_vector_name: {index_vector_name}, key: {api_key}")
        with SearchClient(endpoint=service_endpoint, index_name=index_vector_name, credential=AzureKeyCredential(api_key)) as search_client:
            result = search_client.upload_documents(
                documents=documents
            )

            success_count = sum(1 for r in result if r.succeeded)
            logging.info(f"Successfully uploaded filename: `{documents[0].get('filename', '')}`, total documents: {success_count} / {len(documents)} to Azure AI Search Vector Index: `{index_vector_name}`")
    except Exception as e:
        logging.exception(
            f"Failed to upload filename: `{documents[0].get('filename', '')}` to Azure AI Search Vector Index `{index_vector_name}`"
        )

def extract_blob_name_from_url(url:str) -> str:
    try:
        extracted_blob_name = url.split("/")[-1]
        logging.info(f"Extracted blob name from URL: `{url}` is {extracted_blob_name}")
        return extracted_blob_name
    except Exception as e:
        logging.exception(f"Failed to extract blob name from URL: `{url}`:{str(e)}")
        return ""

def load_json_from_blob(blob_name:str) -> dict:
    try:
        blob_service_client = BlobServiceClient.from_connection_string(AZURE_STORAGE_CONNECTION_STRING)

        blob_client = blob_service_client.get_blob_client(
            container=AZURE_STORAGE_PROCESSED_CONTAINER_NAME,
            blob=blob_name
        )

        content = blob_client.download_blob().readall()

        logging.info(f"Downloaded content from blob: `{blob_name}`, blob content: {json.loads(content)}")

        return json.loads(content)
    except Exception as e:
        logging.exception(f"Failed to download blob `{blob_name}`: {str(e)}")
        return {}

def reorder_dict_fields(data: dict) -> dict:
    new_data = OrderedDict()

    try:
        if "id" in data:
            new_data["id"] = data["id"]

        for k,v in data.items():
            if k not in ("id", "text"):
                new_data[k] = v

        if "text" in data:
            new_data["text"] = data["text"]

        return new_data
    except Exception as e:
        logging.exception(f"Failed to reorder dict fields: {str(e)}")
        return data

def upload_processed_json_to_blob(data: dict):
    try:
        connection_str = AZURE_STORAGE_CONNECTION_STRING
        container_name = AZURE_STORAGE_PROCESSED_CONTAINER_NAME

        blob_service_client = BlobServiceClient.from_connection_string(connection_str)
        container_client = blob_service_client.get_container_client(container_name)

        try:
            container_client.create_container()
        except Exception as e:
            logging.info(f"Container `{container_name}` already exists. Continuing with upload.")

        filename = data.get("filename", "")
        filename = re.sub(r'[^\w\-_\. ]', '_', filename)
        filename_no_ext = re.sub(r'\.[^.]+$','',filename)

        ret_dict = reorder_dict_fields(data)
        blob_name = f"{filename_no_ext}.json"

        blob_client = container_client.get_blob_client(blob_name)
        blob_client.upload_blob(json.dumps(ret_dict, ensure_ascii=False, indent=4), overwrite=True)
        logging.info(f"Uploaded processed JSON to blob: `{blob_name}`")
    except Exception as e:
        logging.exception(f"Failed to upload results to blob storage: {str(e)}")

def upload_pdf_image_to_blob(image_base64: str, pdf_filename:str, image_index: int) -> str:

    try:
        connection_str = AZURE_STORAGE_CONNECTION_STRING
        container_name = AZURE_STORAGE_SOURCE_CONTAINER_NAME

        blob_service_client = BlobServiceClient.from_connection_string(connection_str)
        container_client = blob_service_client.get_container_client(container_name)

        try:
            container_client.create_container()
            logging.info(f"Container `{container_name}` created successfully.")
            
        except Exception as e:
            logging.info(f"Container `{container_name}` already exists or failed to create: {str(e)}")

        image_filename = generate_pdf_image_filename(pdf_filename, image_index)

        image_bytes = base64.b64decode(image_base64)

        blob_client = container_client.get_blob_client(image_filename)

        blob_client.upload_blob(image_bytes, overwrite=True,content_settings=ContentSettings(content_type="image/jpeg"))

        logging.info(f"[PDF Image Extraction] Uploaded image `{image_filename}` from `{pdf_filename}`")

        return blob_client.url

    except Exception as e:
        logging.exception(f"[PDF Image Extraction] Failed to upload image `{image_filename}` from `{pdf_filename}`: {str(e)}")

        return ""


def generate_pdf_image_filename(pdf_filename: str, image_index: int) -> str:

    pdf_stem = Path(pdf_filename).stem

    pdf_stem = re.sub(
        r"[^\w\-\(\)\.]+",
        "_",
        pdf_stem
    )

    pdf_stem = pdf_stem.strip("_.")

    if not pdf_stem:
        pdf_stem = "unknown_pdf"

    filename = f"{pdf_stem}_from_pdf_{image_index}.png"

    return filename




app = func.FunctionApp(http_auth_level=func.AuthLevel.ANONYMOUS)        

@app.route(route="document_cracking", methods=["POST"])
async def document_cracking(req: func.HttpRequest) -> func.HttpResponse:
    logging.info("[Document Cracking] Received request for document cracking.")

    try:
        req_body = req.get_json()
        logging.info(f"[Document Cracking] Received request body: {req_body}")

        values = req_body.get("values", [])
        data = values[0].get("data", {}) if values else {}

        results = {}
        results["values"] = []

        logging.info(f"[Document Cracking] Processing {len(values)} documents.")
        logging.info(f"[Document Cracking] Processing document cracking for data: {data}")

        for item in values:

            data = item.get("data", {})

            record_id = item.get("recordId", "")
            raw_text = data.get("text", "")
            image_markers = data.get("image_markers", []) or []
            filename = data.get("filename", "")
            url = data.get("url", "")
            filetype = data.get("filetype", "")
            
            image_count = len(image_markers)
            cleaned_text = normalize_text(raw_text)

            results["values"].append({
                "recordId": record_id,
                "data": {
                    "filename": filename,
                    "filetype": filetype,
                    "url": url,
                    "image_count": image_count,
                    "text": cleaned_text
                }
            })

            logging.info(f"[Document Cracking] Processing recordId={record_id} with filename={filename}, filetype={filetype}, url={url}, image_count={image_count}, text={cleaned_text[:100]}")
            # upload_processed_json_to_blob(data)

        logging.info(f"[Document Cracking] Processed results: {results} in Document Cracking.")
        results_json = json.dumps(results, ensure_ascii=False, indent=4)

        return func.HttpResponse(
            body=results_json,
            status_code=200,
            mimetype="application/json"
        )

    except Exception as e:
        logging.exception(f"Failed to process document cracking request: {str(e)}")
        return func.HttpResponse(
            body=str(e),
            status_code=500,
            mimetype="application/json"
        )

@app.route(route="extract_pdf_images", methods=["POST"])
def extract_pdf_images(req: func.HttpRequest) -> func.HttpResponse:

    logging.info("[Extract PDF Images] Received request for extracting PDF images.")

    try:
        req_body = req.get_json()

        values = req_body.get("values", [])

        results = {
            "values": []
        }

        for item in values:

            record_id = item.get("recordId", "")
            data = item.get("data", {})
            filename = data.get("filename", "")
            filetype = data.get("filetype", "")
            url = data.get("url", "")
            images = data.get("images", []) or []
            image_count = len(images)

            uploaded_count = 0

            data.pop("image_markers", None)
            data.pop("images", None)

            if filetype == "application/pdf":

                logging.info(f"[Extract PDF Images] filename={filename}, filetype={filetype}, image_count={image_count}")

                

                for image_index, image in enumerate(images, start=1):
                    if not isinstance(image, dict):
                        logging.warning(f"[Extract PDF Images] Invalid image object: filename={filename}, image_index={image_index}")
                        continue

                    # upload image 

                    image_base64 = image.get("data", "")

                    if not image_base64:

                        logging.warning(f"[Extract PDF Images] Missing image data: filename={filename}, image_index={image_index}")

                        continue

                    image_url = upload_pdf_image_to_blob(
                        image_base64=image_base64,
                        pdf_filename=filename,
                        image_index=image_index
                    )

                    if image_url:
                        uploaded_count += 1
                        logging.info(f"[Extract PDF Images] Uploaded image: filename={filename}, image_index={image_index}, image_url={image_url}")

                    else:
                        logging.warning(f"[Extract PDF Images] Failed to upload image: filename={filename}, image_index={image_index}")

            else:
                logging.info(f"[Extract PDF Images] Skipped non-PDF file: filename={filename}, filetype={filetype}")
            
            upload_processed_json_to_blob(data)

            results["values"].append({
                "recordId": record_id,
                "data": {
                    "image_count": image_count
                }
            })

            logging.info(f"[Extract PDF Images] Finished: filename={filename}, uploaded_count={uploaded_count}, image_count={image_count}")

        results_json = json.dumps(results, ensure_ascii=False, indent=4)
        return func.HttpResponse(
            body=results_json,
            status_code=200,
            mimetype="application/json"
        )

    except Exception as e:
        logging.exception(f"[Extract PDF Images] Failed: {e}")

        return func.HttpResponse(
            body=str(e),
            status_code=500,
            mimetype="application/json"
        )
                


@app.route(route="http_trigger")
def http_trigger(req: func.HttpRequest) -> func.HttpResponse:

    return func.HttpResponse(
        f"Pydantic version: {pydantic.__version__}",
        status_code=200
    )


    














    

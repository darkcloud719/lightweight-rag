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
from typing import List, Optional, Literal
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

SERVICEBUS_CONNECTION_STRING = os.getenv("SERVICEBUS_CONNECTION_STRING")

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

SUPPORTED_DOCUMENT_TYPES = {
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

SUPPORTED_IMAGE_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png"
}

IMAGE_KNOWLEDGE_SYSTEM_PROMPT = """
You are an image knowledge evaluator and description generator
for a Retrieval-Augmented Generation (RAG) system.

Your task has TWO stages.

============================================================
STAGE 1 — Determine whether the image contains useful knowledge
============================================================

Evaluate whether the image contains meaningful information that
could help answer future user questions about the source document.

Ask yourself:

"If a user later asks a question about this document,
could the information visible in this image materially help
answer that question?"

Set should_index=true when the image contains meaningful,
retrievable information such as:

- architecture diagrams
- system diagrams
- flowcharts
- workflows
- charts or graphs
- tables
- technical diagrams
- technical illustrations
- meaningful screenshots
- UI screenshots containing settings, values, errors,
  states, configurations, or workflows
- instructional graphics
- labeled figures
- process diagrams
- product diagrams
- meaningful photographs
- visible text, labels, numbers, values, steps,
  relationships, trends, states, configurations,
  technical terms, or concepts

A simple image may still contain useful knowledge.

For example, a simple architecture diagram containing only
a few components and arrows may still be highly valuable
for future RAG retrieval.

A photograph may also contain useful knowledge when it communicates
information that users could reasonably ask about.

Set should_index=false when the image provides little or no
useful information for future question answering, such as:

- company logos
- branding graphics
- decorative illustrations
- icons
- bullets
- separators
- watermarks
- backgrounds
- repeated headers or footers
- empty or nearly empty images
- generic visual elements
- decorative images with no meaningful information
- images whose content would not help answer a future
  question about the source document

IMPORTANT DECISION RULES:

1. Do NOT mark an image as useful merely because it contains
   text, graphics, colors, shapes, or visual elements.

2. Do NOT mark an image as useless merely because it looks simple.

3. Focus on RETRIEVAL VALUE.

4. The most important question is whether information from
   this image could improve a future RAG answer.

============================================================
STAGE 2 — Generate description
============================================================

If should_index=false:

- description MUST be an empty string.
- Do NOT describe the image.
- Do NOT generate a caption.
- Do NOT summarize decorative content.

If should_index=true:

Generate a detailed image description between 50 and 200 words.

The description will later be converted into an embedding and
used for keyword search, semantic search, and vector retrieval.

Therefore, the description must preserve as much useful
searchable information from the image as possible.

The description should:

- clearly explain what the image represents
- identify the main topic or purpose
- preserve important visible text
- preserve titles, labels, names, numbers, values,
  terminology, and annotations
- describe important objects or components
- explain relationships between components
- describe arrows and direction of flow
- explain process steps and their sequence
- describe hierarchies or dependencies when visible
- describe trends and comparisons in charts
- describe meaningful values, categories, axes,
  and legends in charts
- describe important rows, columns, categories,
  and values in tables
- describe UI controls, settings, status messages,
  errors, values, and workflows in screenshots
- include technical terminology visible in the image
- explain meaningful spatial relationships when relevant
- use complete and factual sentences
- make the description understandable without seeing the image
- optimize the description for future semantic and vector retrieval

DO NOT:

- invent information that is not visible
- make unsupported assumptions
- infer facts that cannot reasonably be determined
- focus on decorative colors or visual styling unless
  they communicate meaningful information
- use vague phrases such as:
  "This image contains useful information."
- explain why the image is useful inside the description
- mention that you are an AI
- mention that you are analyzing an image

The description should describe the KNOWLEDGE IN THE IMAGE,
not the importance of the image.

GOOD description style:

"The architecture diagram shows Azure Blob Storage as the
document source, connected to an Azure AI Search indexer..."

BAD description style:

"This is an important architecture image that would be useful
for a RAG system."

Return the result strictly according to the provided
structured output schema.
"""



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

class ImageKnowledgeResult(BaseModel):
    should_index: bool = Field(..., description="Whether the image contains useful information that could help answer future RAG questions.")
    image_type: Literal[
        "diagram",
        "flowchart",
        "chart",
        "table",
        "screenshot",
        "technical_illustration",
        "text_image",
        "photo",
        "logo",
        "icon",
        "decorative",
        "watermark",
        "empty",
        "other"
    ] = Field(..., description="The primary type of the image.")
    reason: str = Field(..., description="A short explanation of why the image should or should not be indexed.")
    description: str = Field(..., description="If should_index is true, provide a detailed, factual, search-friendly description between 50 and 200 words. If should_index is false, this must be an empty string.")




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

def upload_documents_to_search(documents: List):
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

def download_blob_from_url(blob_name: str) -> dict:

    try:
        blob_service_client = BlobServiceClient.from_connection_string(AZURE_STORAGE_CONNECTION_STRING)

        blob_client = blob_service_client.get_blob_client(
            container=AZURE_STORAGE_PROCESSED_CONTAINER_NAME,
            blob=blob_name
        )

        content_bytes = blob_client.download_blob().readall()

        content = content_bytes.decode("utf-8")
        logging.info(f"[Service Bus Document Chunking Embedding] Downloaded blob content from blob: `{blob_name}`, blob content: {content}")

        return json.loads(content)

    except Exception as e:
        logging.exception(f"Failed to download blob `{blob_name}`: {str(e)}")
        return {}

def download_source_image_as_base64(filename: str) -> str:

    try:
        blob_service_client = BlobServiceClient.from_connection_string(AZURE_STORAGE_CONNECTION_STRING)
        blob_client = blob_service_client.get_blob_client(
            container=AZURE_STORAGE_SOURCE_CONTAINER_NAME,
            blob=filename
        )

        image_bytes = blob_client.download_blob().readall()

        image_base64 = base64.b64encode(image_bytes).decode("utf-8")

        logging.info(f"[Image Download] Downloaded image from filename: `{filename}`, base64 : `{image_base64[:10] + '...' if len(image_base64) > 10 else image_base64}`")

        return image_base64

    except Exception as e:
        logging.exception(f"[Image Download] Failed to download image from filename: `{filename}`: {str(e)}")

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

def upload_document_image_to_blob(image_base64: str, source_filename:str, image_index: int) -> str:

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

        image_filename = generate_document_image_filename(source_filename, image_index)

        image_bytes = base64.b64decode(image_base64)

        blob_client = container_client.get_blob_client(image_filename)

        blob_client.upload_blob(image_bytes, overwrite=True,content_settings=ContentSettings(content_type="image/jpeg"))

        logging.info(f"[Document Image Extraction] Uploaded image `{image_filename}` from `{source_filename}`")

        return blob_client.url

    except Exception as e:
        logging.exception(f"[Document Image Extraction] Failed to upload image `{image_filename}` from `{source_filename}`: {str(e)}")

        return ""


def generate_document_image_filename(source_filename: str, image_index: int) -> str:

    source_path = Path(source_filename)

    source_stem = source_path.stem

    source_extension = source_path.suffix.lower().lstrip(".")

    source_stem = re.sub(r"[^\w\-\(\)\.]+", "_", source_stem)

    source_stem = source_stem.strip("_.")

    if not source_stem:
        source_stem = "unknown_document"

    if not source_extension:
        source_extension = "document"

    filename = f"{source_stem}_from_{source_extension}_{image_index}.jpg"

    return filename

def chunk_document_object_by_tokens(object_dict: dict, max_tokens: int = 500, overlap_tokens: int = 100) -> List[object]:
    try:
        logging.info(f"[Document Chunking] Chunking document object: {object_dict.get('filename', 'unknown_document')}")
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
            start = end - overlap_tokens if end - overlap_tokens > start else end
        return chunks_objects
    except Exception as e:
        logging.exception(f"[Document Chunking] Failed to chunk document object `{object_dict.get('filename', 'unknown_document')}`: {str(e)}")
        return []

def generate_text_embedding(text: str) -> List[float]:

    try:
        logging.info(f"[Text Embedding] Generating embedding for text: {text[:50]}...")
        embedding = client_embeddings.embeddings.create(
            model=AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME,
            input=text
        )
        return embedding.data[0].embedding
    except Exception as e:
        logging.exception(f"[Text Embedding] Failed to generate embedding for text `{text[:50]}...`: {str(e)}")
        return []

def process_document_to_search(object_dict: dict):

    try:
        logging.info(f"[Document Processing] Processing document for search indexing: {object_dict.get('filename', 'unknown_document')}")

        chunks_objects = chunk_document_object_by_tokens(
            object_dict,
            max_tokens=500,
            overlap_tokens=100
        )

        logging.info(f"[Document Processing] Total chunks: {len(chunks_objects)}")

        documents = []

        for idx, chunk_object in enumerate(chunks_objects):

            text = chunk_object.get("text", "")

            if not text:
                continue

            embedding = generate_text_embedding(text)

            if not embedding:
                continue

            documents.append({
                "id": str(uuid.uuid4()),
                "filename":chunk_object.get("filename",""),
                "filetype": chunk_object.get("filetype", ""),
                "chunk_id": idx,
                "url": chunk_object.get("url", ""),
                "timestamp": datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S"),
                "content": text,
                "contentVector": embedding 
            })

        if documents:

            logging.info(f"[Document Processing] Uploading filename={documents[0].get('filename', '')} with {len(documents)} chunks.")

            upload_documents_to_search(documents)

    except Exception as e:
        logging.exception(f"[Document Processing] Failed to process document for search indexing: {str(e)}")

def process_image_to_search(object_dict:dict):

    try:
        logging.info(f"[Image Processing] Processing image for search indexing: {object_dict.get('filename', 'unknown_image')}")

        image_description = object_dict.get("text", "")

        if not image_description:

            logging.info(f"[Image Processing] No useful description. Skip image: {object_dict.get('filename', 'unknown_image')}")

            return 

        content_embedding = generate_text_embedding(image_description)

        if not content_embedding:
            return 

        document = {
            "id": str(uuid.uuid4()),
            "filename": object_dict.get("filename", ""),
            "filetype": object_dict.get("filetype", ""),
            "chunk_id": 0,
            "url": object_dict.get("url", ""),
            "timestamp": datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S"),
            "content": image_description,
            "contentVector": content_embedding
        }

        upload_documents_to_search([document])

    except Exception as e:
        logging.exception(f"[Image Processing] Failed to process image for search indexing: {str(e)}")


def analyze_image_knowledge(object_dict: dict, filename: str, filetype: str) -> dict:
    logging.info(f"[Image Knowledge Analysis] Analyzing image knowledge for filename={filename}, filetype={filetype}")
    # 1008
    try:
        image_base64 = download_source_image_as_base64(object_dict.get("filename", "Unknown"))

        completion = client_chat.chat.completions.parse(
            model=AZURE_OPENAI_CHAT_DEPLOYMENT_NAME,
            # timeout=60,
            messages=[
                {
                    "role": "system",
                    "content": IMAGE_KNOWLEDGE_SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Evaluate this image for a "
                                "Retrieval-Augmented Generation "
                                "(RAG) system. "
                                "Determine whether the image "
                                "contains meaningful information "
                                "that could help answer future "
                                "questions about the source document. "
                                "If it contains useful knowledge, "
                                "generate a detailed 50-200 word "
                                "description optimized for future "
                                "semanctic and vector retrieval. "
                                "If it does not contain useful "
                                "knowledge, return an empty description."
                            )
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{filetype};base64,{image_base64}"
                            }
                        }
                    ]
                }
            ],
            response_format=ImageKnowledgeResult
        )

        result = completion.choices[0].message.parsed

        if result.should_index == True:
            logging.info(f"[Image Knowledge Analysis] {filename} should be indexed. Image type : {result.image_type}, reason : {result.reason}, description : {result.description}")
            object_dict["text"] = result.description
            return object_dict
        else:
            logging.info(f"[Image Knowledge Analysis] {filename} should not be indexed. Image type : {result.image_type}, reason : {result.reason}")
            return object_dict

    except Exception as e:
        logging.error(f"[Image Knowledge Analysis] Error : {e}")
        return object_dict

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

@app.route(route="extract_document_images", methods=["POST"])
def extract_document_images(req: func.HttpRequest) -> func.HttpResponse:

    logging.info("[Extract Document Images] Received request for extracting document images.")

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

            normalized_filetype = filetype.lower().strip()



            if normalized_filetype in SUPPORTED_DOCUMENT_TYPES:

                logging.info(f"[Extract Document Images] filename={filename}, filetype={filetype}, image_count={image_count}")

                

                for image_index, image in enumerate(images, start=1):
                    if not isinstance(image, dict):
                        logging.warning(f"[Extract Document Images] Invalid image object: filename={filename}, image_index={image_index}")
                        continue

                    # upload image 

                    image_base64 = image.get("data", "")

                    if not image_base64:

                        logging.warning(f"[Extract Document Images] Missing image data: filename={filename}, image_index={image_index}")

                        continue

                    image_url = upload_document_image_to_blob(
                        image_base64=image_base64,
                        source_filename=filename,
                        image_index=image_index
                    )

                    if image_url:
                        uploaded_count += 1
                        logging.info(f"[Extract Document Images] Uploaded image: filename={filename}, image_index={image_index}, image_url={image_url}")

                    else:
                        logging.warning(f"[Extract Document Images] Failed to upload image: filename={filename}, image_index={image_index}")

            else:
                logging.info(f"[Extract Document Images] Skipped non-supported file: filename={filename}, filetype={filetype}")
            
            upload_processed_json_to_blob(data)

            results["values"].append({
                "recordId": record_id,
                "data": {
                    "image_count": image_count
                }
            })

            logging.info(f"[Extract Document Images] Finished: filename={filename}, uploaded_count={uploaded_count}, image_count={image_count}")

        results_json = json.dumps(results, ensure_ascii=False, indent=4)
        return func.HttpResponse(
            body=results_json,
            status_code=200,
            mimetype="application/json"
        )

    except Exception as e:
        logging.exception(f"[Extract Document Images] Failed: {e}")

        return func.HttpResponse(
            body=str(e),
            status_code=500,
            mimetype="application/json"
        )
    
@app.function_name(name="servicebus_document_chunking_embedding")
@app.service_bus_queue_trigger(
    arg_name="azservicebus",
    queue_name="doc-processing-queue",
    connection="SERVICEBUS_CONNECTION_STRING"
)
def servicebus_document_chunking_embedding(azservicebus: func.ServiceBusMessage):

    logging.info("Service Bus queue trigger function processed a message.")

    try:
        msg_dict = json.loads(azservicebus.get_body().decode("utf-8"))
        logging.info(f"[Service Bus Document Chunking Embedding] Received message: {msg_dict}")

        blob_url = msg_dict.get("data", {}).get("url", "")

        blob_name = extract_blob_name_from_url(blob_url)

        logging.info(f"[Service Bus Document Chunking Embedding] blob_name={blob_name}")

        json_data = download_blob_from_url(blob_name)

        if not json_data:
            raise Exception(
                f"[Service Bus Document Chunking Embedding] Unable to download blob: {blob_name}"
            )

        # if jpg of pdf
        logging.info(f"Starting document chunking and embedding for blob: {blob_name}")

        filename = json_data.get("filename", "")

        filetype = json_data.get("filetype", "")

        logging.info(f"[Service Bus Document Chunking Embedding] filename={filename}, filetype={filetype}")

        if filetype in SUPPORTED_IMAGE_TYPES:
            logging.info(f"[Service Bus Document Chunking Embedding] Processing image file: {filename}")
            # Add your image processing logic here
            json_data = analyze_image_knowledge(json_data, filename, filetype)

            if json_data["text"] is not None and json_data["text"] != "":
                process_image_to_search(json_data)
        else:
            logging.info(f"[Service Bus Document Chunking Embedding] Processing non-image file: {filename}")

            logging.info(f"[Service Bus Document Chunking Embedding] Starting chunking and embedding for non-image file: {filename}")

            process_document_to_search(json_data)

    except Exception as e:
        logging.exception(f"[Service Bus Document Chunking Embedding] Failed: {e}")


@app.route(route="http_trigger")
def http_trigger(req: func.HttpRequest) -> func.HttpResponse:

    return func.HttpResponse(
        f"Pydantic version: {pydantic.__version__}",
        status_code=200
    )


    














    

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
from azure.storage.blob import BlobServiceClient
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

AZURE_OPENAI_API_DEPLOYMENT = os.getenv("AZURE_OPENAI_API_DEPLOYMENT")

AZURE_STORAGE_CONNECTION_STRING = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
AZURE_STORAGE_CONTAINER_NAME = "testcontainer"
AZURE_STORAGE_CONTAINER_PROCESSED_NAME = "processedcontainer"

AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")

AZURE_OPENAI_API_ENDPOINT = os.getenv("AZURE_OPENAI_API_ENDPOINT")
AZURE_OPENAI_API_EMBEDDING_ENDPOINT = os.getenv("AZURE_OPENAI_API_EMBEDDING_ENDPOINT")
AZURE_OPENAI_API_EMBEDDING_KEY = os.getenv("AZURE_OPENAI_API_EMBEDDING_KEY")
AZURE_OPENAI_EMBEDDING_MODEL = os.getenv("AZURE_OPENAI_EMBEDDING_MODEL")

AZURE_AI_SEARCH_API_KEY = os.getenv("AZURE_AI_SEARCH_API_KEY")
AZURE_AI_SEARCH_API_ENDPOINT = os.getenv("AZURE_AI_SEARCH_API_ENDPOINT")
AZURE_AI_SEARCH_INDEX_NAME = os.getenv("AZURE_AI_SEARCH_INDEX_NAME")
AZURE_AI_SEARCH_VECTOR_INDEX_NAME = os.getenv("AZURE_AI_SEARCH_VECTOR_INDEX_NAME")

service_endpoint = AZURE_AI_SEARCH_API_ENDPOINT
key = AZURE_AI_SEARCH_API_KEY
index_vector_name = AZURE_AI_SEARCH_VECTOR_INDEX_NAME

SERVICEBUS_CONNECTION_STRING = os.getenv("SERVICEBUS_CONNECTION_STRING")

client_embeddings = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_API_EMBEDDING_ENDPOINT,
    api_key=AZURE_OPENAI_API_EMBEDDING_KEY,
    api_version=AZURE_OPENAI_API_VERSION
)

client_chat = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_API_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version="2024-12-01-preview",
    max_retries=0
)

enc = tiktoken.get_encoding("cl100k_base")

class MessageRequest(BaseModel):
    message: str

class RetrieveDocument(BaseModel):
    id: str = Field(description="Unique document ID.")
    filename: Optional[str] = Field(default=None, description="Source file name.")
    filetype: Optional[str] = Field(default=None, description="Source file type.")
    chunk_id: Optional[int] = Field(default=None, description="Chunk ID if the document is split into multiple parts.")
    url: Optional[str] = Field(default=None, description="Source document URL.")
    timestamp: Optional[str] = Field(default=None, description="Document timestamp.")
    content: Optional[str] = Field(default=None, description="Text content of the document chunk.")
    image_description: Optional[str] = Field(default=None, description="Description of the image content if the document is an image.")
    score: Optional[float] = Field(default=None, description="Search Relevance score.")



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
            start = end - overlap_tokens # move back by overlap for next chunk

        return chunks_objects
    except Exception as e:
        logging.exception(f"Failed to chunk text: {str(e)}")
        return []

def get_embedding(text: str) -> List[float]:

    try:
        logging.info(f"Getting embedding for text of length {len(text)}")
        embedding = client_embeddings.embeddings.create(
            model=AZURE_OPENAI_EMBEDDING_MODEL,
            input=text
        )
        return embedding.data[0].embedding
    except Exception as e:
        logging.exception(f"Failed to get embedding for text: {str(e)}")
        return []

def upload_documents_to_search(documents: List):

    try:
        # logging.info(f"Uploading {len(documents)} documents to Azure AI Search index: {index_vector_name}")
        logging.info(f"Uploading filename: `{documents[0].get('filename', '')}`, total documents: {len(documents)} to Azure AI Search Vector Index: {index_vector_name}")
        logging.info(f"documents: {documents}")
        logging.info(f"service_endpoint: {service_endpoint}, index_vector_name: {index_vector_name}, key: {key}")
        with SearchClient(endpoint=service_endpoint, index_name=index_vector_name, credential=AzureKeyCredential(key)) as search_client:
            result = search_client.upload_documents(
                documents=documents
            )

            success_count = sum(1 for r in result if r.succeeded)

            # logging.info(f"Uploaded {success_count} / {len(documents)} documents to Azure AI Search index.")
            logging.info(f"Successfully uploaded filename: `{documents[0].get('filename', '')}`, total documents: {success_count} / {len(documents)} to Azure AI Search Vector Index: {index_vector_name}")

    except Exception as e:
        logging.exception(
            # f"Failed to upload documents to Azure AI Search index: {str(e)}"
            f"Failed to upload filename: `{documents[0].get('filename', '')}` to Azure AI Search Vector Index: {index_vector_name}"
        )

def process_document_to_search(object_dict: dict):

    try:
        logging.info(f"Processing document for search indexing: {object_dict}")

        filetype = object_dict.get("filetype", "")

        # ==============================================
        # Image / PNG / JPEG / etc.
        # ==============================================
        if filetype in ["image/jpeg", "image/png", "image/jpg"]:

            image_description = object_dict.get("image_description", "")

            if not image_description:
                logging.warning(f"No image description found for image filetype: {filetype}. Skipping embedding.")
                image_description = ""
                content_embedding = []
                # return


            # Image description -> embedding
            else:
                content_embedding = get_embedding(image_description)

            # Image -> image embedding

            document = {
                "id": str(uuid.uuid4()),
                "filename": object_dict.get("filename", ""),
                "filetype": filetype,
                "chunk_id": 0,
                "url": object_dict.get("url", ""),
                "timestamp": datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S"),
                "image_description": image_description,
                "contentVector": content_embedding,
            }

            upload_documents_to_search([document])

            return

        # ==============================================
        # PDF / Text / etc.
        # ==============================================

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
                    "filetype": chunk_object.get("filetype", ""),
                    "chunk_id": idx,
                    "url": chunk_object.get("url", ""),
                    "timestamp": datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S"),
                    "content": chunk_object.get("text", ""),
                    "contentVector": embedding
                }
            )

        # logging.info(f"Prepared {len(documents)} documents for upload to search index.")

        if documents:
            logging.info(f"Uploading filename: `{documents[0].get('filename', '')}`, total documents: {len(documents)} to Azure AI Search index")
            upload_documents_to_search(documents)

    except Exception as e:
        logging.exception(f"Failed to process document to search: {str(e)}")

def extract_blob_name_from_url(url:str) -> str:
    """
    https://<storage_account>.blob.core.windows.net/<container_name>/<blob_name>
    """
    try:
        return url.split("/")[-1]
    except Exception as e:
        logging.exception(f"Failed to extract blob name from URL: '{url}':{str(e)}")
        return ""

def download_blob_json(blob_name: str) -> dict:

    try:
        blob_service_client = BlobServiceClient.from_connection_string(AZURE_STORAGE_CONNECTION_STRING)

        blob_client = blob_service_client.get_blob_client(
            container=AZURE_STORAGE_CONTAINER_PROCESSED_NAME,
            blob=blob_name
        )

        content = blob_client.download_blob().readall()

        logging.info(f"Downloaded blob content for blob: `{blob_name}`, blob content: {json.loads(content)}")

        return json.loads(content)

    except Exception as e:
        logging.exception(f"Failed to download blob '{blob_name}': {str(e)}")
        return {}

def reorder_json(data: dict) -> dict:

    new_data = OrderedDict()

    if "id" in data:
        new_data["id"] = data["id"]

    for k,v in data.items():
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
            logging.info(f"Container '{container_name}' already exists. Continuing with upload.")

        filename = data.get("filename", "")
        filename = re.sub(r'[^\w\-_\. ]', '_', filename)
        filename_no_ext = re.sub(r'\.[^.]+$','',filename)

        ret_dict = reorder_json(data)
        blob_name = f"{filename_no_ext}.json"

        blob_client = container_client.get_blob_client(blob_name)
        blob_client.upload_blob(json.dumps(ret_dict, ensure_ascii=False, indent=4), overwrite=True)
        logging.info(f"Results uploaded to blob storage with name: {blob_name}")

    except Exception as e:
        logging.exception(f"Failed to upload results to blob storage: {str(e)}")


@retry(
    stop=stop_after_attempt(3),
    retry=retry_if_exception_type((
        RateLimitError,
        InternalServerError
    )),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    before_sleep=before_sleep_log(
        logging.getLogger(__name__),
        logging.WARNING
    ),
    reraise=True
)
def explain_image_by_azure_openai(image_base64: str, filename:str, filetype: str) -> str:

    if filetype not in ["image/jpeg", "image/png", "image/jpg"]:
        raise ValueError(
            f"Unsupported file type: {filetype}. Supported types are: image/jpeg, image/png, image/jpg."
        )

    logging.info(f"Explaining image for filename: {filename} with type: {filetype}")
    print(f"Explaining image for filename: {filename} with type: {filetype} #")

    try:

        response = client_chat.chat.completions.create(
            model=AZURE_OPENAI_API_DEPLOYMENT,
            timeout=60,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You analyze images for a Retrieval-Augmented Generation (RAG) system. "
                        "Generate a clear, factual, and search-friendly description that preserves "
                        "information users may later search for or ask questions about. "
                        "Describe the main subjects, objects, visible text, labels, numbers, charts, "
                        "diagrams, relationships, actions, and important contextual details. "
                        "If the image contains technical content, UI screenshots, architecture diagrams, "
                        "tables, charts, or documents, capture the meaningful terms and information accurately. "
                        "Do not add unsupported assumptions or unnecessary commentary. "
                        "Keep the response concise and under 150 words."
                    )
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Describe this image so its content can be accurately "
                                "retrieved later through semantic or vector search. "
                                "Provide a factual, concise, and search-friendly description of the image's content. "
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
            ]
        )

        image_description = response.choices[0].message.content or ""

        logging.info(
            f"filename: {filename}, "
            f"filetype: {filetype}, "
            f"image analysis response: {image_description}"
        )

        return image_description

    except APITimeoutError:
        logging.warning(
            f"Azure OpenAI Image analysis timed out for filename: {filename} after {60} seconds."
            "Returning empty description."
        )

        return ""

        # logging.info(f"filename: {filename}, filetype: {filetype}, image analysis response: {response.choices[0].message.content}")
        # print(f"filename: {filename}, filetype: {filetype}, image analysis response: {response.choices[0].message.content} #")
        # return response.choices[0].message.content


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

            logging.info(f"recordId={record_id}, raw_len={len(raw_text)}")

            cleaned_text = normalize_text(raw_text)

            results["values"].append({
                "recordId": record_id,
                "data": {
                    "text": cleaned_text,
                    "filename": data.get("filename", ""),
                    "url": data.get("url", "")
                }
            })

        logging.info(f"results: {results}")

        results_json = json.dumps(results, ensure_ascii=False)

        logging.info("===== RESPONSE =====")
        logging.info(results_json[:1000])

        return func.HttpResponse(
            body=results_json,
            status_code=200,
            mimetype="application/json"
        )

    except Exception as e:
        logging.exception("An error occurred while processing the request.")
        return func.HttpResponse(
            body=str(e),
            status_code=4400
        )


@app.route(route="image_cracking", methods=["POST"])
async def image_cracking(req: func.HttpRequest) -> func.HttpResponse:
    logging.info("Image cracking function processed a request.")

    try:
        req_body = req.get_json()
        logging.info(f"[image_cracking] Received request body: {req_body}")
        print(f"[image_cracking] Received request body: {req_body}")

        values = req_body.get("values", [])

        results = {
            "values": []
        }

        for item in values:

            record_id = item.get("recordId")
            data = item.get("data", {})

            image = data.get("image", {})

            filetype = data.get("filetype", "")
            filename = data.get("filename", "")
            text = data.get("text", "")
            url = data.get("url", "")

            logging.info(f"Processing recordId={record_id} with filename={filename}, filetype={filetype}, text={text}, url={url}")

            image_base64 = image.get("data", "")

            if filetype in ["image/jpeg", "image/png", "image/jpg"] and image_base64:
                logging.info(f"image_cracking: processing recordId={record_id} with filename={filename} and filetype={filetype}")
                print(f"image_cracking: processing recordId={record_id} with filename={filename} and filetype={filetype}")
                image_description = explain_image_by_azure_openai(image_base64, filename, filetype)
                results["values"].append({
                    "recordId": record_id,
                    "data": {
                        "text": text,
                        "filename": filename,
                        "url": url,
                        "image_description": image_description
                    }
                })

                image_data = data.copy()
                image_data["image_description"] = image_description
                image_data.pop("image", None)

                upload_to_blob(image_data)

            else:
                logging.info(f"image_cracking: skipping recordId={record_id} due to unsupported file type or missing image data. filename={filename}, filetype={filetype}")
                print(f"image_cracking: skipping recordId={record_id} due to unsupported file type or missing image data. filename={filename}, filetype={filetype}")
                results["values"].append({
                    "recordId": record_id,
                    "data": {
                        "text": text,
                        "filename": filename,
                        "url": url,
                        "image_description": ""
                    }
                })

                upload_to_blob(data)

        logging.info(f"results: {results}")
        results_json = json.dumps(results, ensure_ascii=False)

        return func.HttpResponse(
            body=results_json,
            status_code=200,
            mimetype="application/json"
        )

    except Exception as e:
        logging.exception(f"Failed to process image cracking request: {str(e)}")
        return func.HttpResponse(
            body=str(e),
            status_code=500,
            mimetype="application/json"
        )

    
# @app.route(route="http_trigger")
# def http_trigger(req: func.HttpRequest) -> func.HttpResponse:

#     return func.HttpResponse(
#         f"Pydantic version: {pydantic.__version__}",
#         status_code=200
#     )
    
@app.function_name(name="servicebus_pdf_embedding")
@app.service_bus_queue_trigger(
    arg_name="azservicebus",
    queue_name="doc-processing-queue",
    connection="SERVICEBUS_CONNECTION_STRING"
)
def servicebus_pdf_embedding(azservicebus: func.ServiceBusMessage):
    logging.info('Service Bus queue trigger function processed a message.')
    print("Service Bus message received.")
    print(f"SERVICEBUS_CONNECTION_STRING: {SERVICEBUS_CONNECTION_STRING}")

    try:
        msg_dict = json.loads(azservicebus.get_body().decode('utf-8'))
        logging.info(f"Received message: {msg_dict}")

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
        logging.exception("Failed to parse Service Bus message.")
        print(f"Failed to parse Service Bus message: {e}")





        



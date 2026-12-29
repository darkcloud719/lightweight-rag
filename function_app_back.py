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


# from agent_framework import Agent, tool
# from agent_framework.foundry import FoundryChatClient
from azure.identity import AzureCliCredential, DefaultAzureCredential
# from azure.servicebus import ServiceBusClient, ServiceBusMessage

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


# @tool(approval_mode="never_require")
# def retrieve_knowledge(
#     query: Annotated[str, Field(description="Search the knowledge base for relevant documents related to the query.")],
# ) -> list[RetrievedDocument]:
#     """Tool function to retrieve knowledge from Azure AI Search based on a query."""
#     try:
#         print(f"Retrieving knowledge for query: {query} #")
#         logging.warning(f"Retrieving knowledge for query: {query}")
#         # with SearchClient(service_endpoint, index_vector_name, AzureKeyCredential(key)) as search_client:
#         #     results = search_client.search(
#         #         query_type=QueryType.SEMANTIC,
#         #         search_text=query,
#         #         include_total_count=True,
#         #         top=2,
#         #         semantic_configuration_name="my-semantic-config"
#         #     )

#         #     all_results = list(results)
#         #     logging.info(f"Search returned {len(all_results)} results out of {results.get_count()} total matches.")
#         #     if not all_results:
#         #         logging.info("No relevant documents found in search index.")
#         #         return "No relevant documents found."
#         #     response = []
#         #     for result in all_results:
#         #         content = result.get("content", "")
#         #         filename = result.get("filename", "")
#         #         chunk_id = result.get("chunk_id", "")
#         #         logging.info(f"Result - filename: {filename}, chunk_id: {chunk_id}, content length: {len(content)}")
#         #         response.append(f"Filename: {filename}, Chunk ID: {chunk_id}, Content: {content}")
#         #     logging.info(f"Formatted search results: {response}")
#         #     return "\n\n".join(response)
#         with SearchClient(service_endpoint, index_vector_name, AzureKeyCredential(key)) as search_client:
#             results = search_client.search(
#                 search_text=query,
#                 query_type=QueryType.SEMANTIC,
#                 semantic_configuration_name="my-semantic-config",
#                 include_total_count=True,
#                 top=2,
#                 select=[
#                     "id",
#                     "filename",
#                     "chunk_id",
#                     "url",
#                     "timestamp",
#                     "content"
#                 ],
#             )

#             retrieved_documents: List[RetrievedDocument] = []

#             for result in results:
#                 document = RetrievedDocument(
#                     id=str(result.get("id","")),
#                     filename=result.get("filename", ""),
#                     chunk_id=result.get("chunk_id", None),
#                     url=result.get("url", ""),
#                     timestamp=result.get("timestamp", ""),
#                     content=result.get("content", ""),
#                     score=result.get("@search.score", 0.0)
#                 )

#                 retrieved_documents.append(document)

#                 print(
#                     f"Retrieved document - "
#                     f"filename: {document.filename}, "
#                     f"chunk_id: {document.chunk_id}, "
#                     f"score: {document.score}, "
#                     f"content_length: {len(document.content) if document.content else 0}, "
#                     f"content: {document.content} #"
#                 )
#                 logging.warning(
#                     f"Retrieved document - "
#                     f"filename: {document.filename}, "
#                     f"chunk_id: {document.chunk_id}, "
#                     f"score: {document.score}, "
#                     f"content_length: {len(document.content) if document.content else 0}, "
#                     f"content: {document.content}"
#                 )


#             print(f"Search returned {len(retrieved_documents)} documents out of {results.get_count()} total matches. #")
#             logging.warning(f"Search returned {len(retrieved_documents)} documents out of {results.get_count()} total matches.")

#             # print(f"Retrieved documents: {json.dumps([doc.dict() for doc in retrieved_documents], ensure_ascii=False, indent=4)} #")
#             # print(
#             #     f"Retrieved documents:"
#             #     f"{json.dumps(
#             #         [doc.model_dump(mode="json") for doc in retrieved_documents],
#             #         ensure_ascii=False,
#             #         indent=4
#             #     )}"
#             # )
#             print(f"Retrieved documents:{retrieved_documents} type:{type(retrieved_documents)}#")
#             logging.warning(f"Retrieved documents: {retrieved_documents} type: {type(retrieved_documents)}")

#             return retrieved_documents
        
#     except Exception as e:
#         logging.exception(f"Failed to retrieve knowledge from Azure AI Search: {str(e)}")
#         print(f"Failed to retrieve knowledge from Azure AI Search: {str(e)} #")
#         return []

# def _create_agent() -> Agent:
#     """Create a hosted agent backed by Azure OpenAI."""
#     return Agent(
#         client=FoundryChatClient(
#             project_endpoint=AZURE_OPENAI_API_ENDPOINT,
#             model=AZURE_OPENAI_API_DEPLOYMENT,
#             credential=DefaultAzureCredential()
#         ),
#         name="HostedAgent",
#         instructions="""
#         You are an enterprise AI assistant.

#         Your primary goal is to provide accurate, trustworthy, and document-grounded answers.

#         MANDATORY WORKFLOW

#         For EVERY user message, you MUST perform the following steps:

#         Step 1:
#         Call the retrieve_knowledge tool using the user's question as the search query.

#         Step 2:
#         Review the retrieved documents.

#         Step 3:
#         Generate the final answer using the retrieved documents as the primary source of truth.

#         IMPORTANT RULES

#         retrieve_knowledge MUST be called before every answer.
#         You are NOT allowed to answer directly without calling retrieve_knowledge.
#         You are NOT allowed to skip tool invocation.
#         You are NOT allowed to rely solely on your own knowledge.
#         Even if the question appears simple, common, public, mathematical, programming-related, or general knowledge, you must still call retrieve_knowledge first.
#         Every question requires retrieval before generation.

#         DOCUMENT USAGE RULES

#         Use retrieved documents as the primary source of truth.
#         Summarize and synthesize information from retrieved documents when appropriate.
#         Cite filenames whenever available.
#         If retrieved documents are relevant, prioritize them over your own knowledge.

#         WHEN NO DOCUMENTS ARE FOUND

#         If retrieve_knowledge returns no relevant documents:

#         Explicitly state that no relevant information was found in the knowledge base.
#         Then provide a best-effort answer using your general knowledge if appropriate.
#         Clearly distinguish between knowledge-base information and general knowledge.

#         FAILURE CONDITION

#         Generating an answer without calling retrieve_knowledge first is considered an incorrect action.

#         Always retrieve before generating.
#         """,
#         tools=[retrieve_knowledge]
#     )

def clean_text(text:str):
    if not text:
        return ""
    
    # remove excessive newlines
    text = re.sub(r"\n{2,}", "\n", text)

    # remove excessive spaces
    text = re.sub(r"[ \t]{2,}", " ", text)

    text = re.sub("\n\d+\n","\n",text)

    return text.strip()

def normalize_text(text:str) -> str:
    # text = clean_text(text)
    # return text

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

def get_embedding(text: str) -> List[float]:
    try:
        logging.info(f"Getting embedding for text of length {len(text)}")
        response = client_embeddings.embeddings.create(
            model=AZURE_OPENAI_EMBEDDING_MODEL,
            input=text
        )
        return response.data[0].embedding
    except Exception as e:
        logging.exception(f"Failed to get embedding for text: {str(e)}")
        return None
    
def upload_documents_to_search(documents: list):

    try:
        logging.info(f"uploading {len(documents)} documents to Azure AI Search index: {index_vector_name}")
        logging.info(f"documents: {documents}")
        logging.info(f"service_endpoint: {service_endpoint}, index_vector_name: {index_vector_name}, key: {key}")
        with SearchClient(endpoint=service_endpoint, index_name=index_vector_name, credential=AzureKeyCredential(key)) as search_client:
            result = search_client.upload_documents(
                documents=documents
            )

            success_count = sum(1 for r in result if r.succeeded)

            logging.info(f"Uploaded {success_count}/{len(result)} documents to Azure AI Search index.")

    except Exception as e:
        logging.exception(
            f"Failed to upload documents to Azure AI Search index: {str(e)}"
        )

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
                # build_doc(
                #     ## 要修改
                #     content=chunk_object.get("text", ""),
                #     contentVector=embedding,
                #     filename=chunk_object.get("filename", ""),
                #     chunk_id=idx
                # )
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
        logging.exception(f"Failed to process document to search: {str(e)}")

def extract_blob_name_from_url(url:str) -> str:
    """
    https://<storage_account>.blob.core.windows.net/<container_name>/<blob_name>
    """
    try:
        return url.split("/")[-1]
    except Exception as e:
        logging.exception(f"Failed to extract blob name from URL '{url}':{str(e)}")
        return None

def download_blob_json(blob_name: str):
    
    try:
        blob_service_client = BlobServiceClient.from_connection_string(AZURE_STORAGE_CONNECTION_STRING)

        blob_client = blob_service_client.get_blob_client(
            container=AZURE_STORAGE_CONTAINER_PROCESSED_NAME,
            blob=blob_name
        )

        content = blob_client.download_blob().readall()

        logging.info(f"Downloaded blob content: {json.loads(content)}")

        return json.loads(content)
    
    except Exception as e:
        logging.exception(f"Failed to download blob '{blob_name}': {str(e)}")
        return None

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
        # container_name = AZURE_STORAGE_CONTAINER_NAME
        container_name = AZURE_STORAGE_CONTAINER_PROCESSED_NAME

        blob_service_client = BlobServiceClient.from_connection_string(connection_str)
        container_client = blob_service_client.get_container_client(container_name)

        try:
            container_client.create_container()
        except Exception as e:
            logging.info(f"Container '{container_name}' may already exist. Continuing with upload.")
            pass

        # timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")

        # filename = results['values'][0]['data']['filename']
        filename = data.get("filename", "")
        filename = re.sub(r'[^\w\-_\. ]', '_', filename)
        filename_no_ext = re.sub(r'\.[^.]+$','',filename)


        # ret_dict = results['values'][0]['data']

        ret_dict = reorder_json(data)

        blob_name = f"{filename_no_ext}.json"

        # upload the results and name blob name with filename
        blob_client = container_client.get_blob_client(blob_name)
        blob_client.upload_blob(json.dumps(ret_dict, ensure_ascii=False, indent=4), overwrite=True)
        logging.info(f"Results uploaded to blob storage with name: {blob_name}")
    
    except Exception as e:
        logging.exception(f"Failed to upload results to blob storage: {str(e)}")




app = func.FunctionApp(http_auth_level=func.AuthLevel.ANONYMOUS)

# @app.route(route="query_agent", methods=["POST"])
# async def query_agent(req: func.HttpRequest) -> func.HttpResponse:
#     logging.info('Python HTTP trigger function processed a request.')

#     try:
#         req_body = req.get_json()
#         logging.info(f"Received request body: {req_body}")

#         data = MessageRequest(**req_body)

#     except ValidationError as e:
#         return func.HttpResponse(
#             body=e.json(),
#             status_code=400,
#             mimetype="application/json"
#         )
    
#     except Exception as e:
#         return func.HttpResponse(
#             body=str(e),
#             status_code=400
#         )
    
#     try:
#         agent = _create_agent()
#         response = await agent.run(data.message)

#         return func.HttpResponse(
#             body=str(response),
#             status_code=200,
#             mimetype="application/json"
#         )
    
#     except Exception as e:
#         logging.exception("Agent execution failed.")

#         return func.HttpResponse(
#             body=str(e),
#             status_code=500
#         )

# @app.route(route="pdf_cracking", methods=["POST"])
# async def pdf_cracking(req: func.HttpRequest) -> func.HttpResponse:
#     logging.info('PDF cracking function processed a request.')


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

            # logging.info(f"Cleaned text: {cleaned_text}")

            results["values"].append({
                "recordId": record_id,
                "data": {
                    "text": cleaned_text,
                    "filename": data.get("filename", ""),
                    "url": data.get("url", "")
                }
            })

            # upload_to_blob(results)

            data["text"] = cleaned_text
            upload_to_blob(data)


        logging.info(f"results: {results}")

        results_json = json.dumps(results, ensure_ascii=False)

            # results_json = json.dumps(results, ensure_ascii=False)
            # results_str = results_json.encode('utf-8', mimetype="application/json")

        logging.info("===== RESPONSE =====")
        logging.info(results_json[:1000])


        return func.HttpResponse(
            # body="PDF cracking functionality is not implemented yet.",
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


# @app.function_name(name="servicebus_pdf_embedding")
# @app.service_bus_queue_trigger(
#     arg_name="azservicebus",
#     queue_name="doc-processing-queue",
#     connection="SERVICEBUS_CONNECTION_STRING"
# )
# def servicebus_pdf_embedding(azservicebus: func.ServiceBusMessage):
#     logging.info('Service Bus queue trigger function processed a message.')

#     try:
#         msg_dict = json.loads(azservicebus.get_body().decode('utf-8'))
#         logging.info(f"Received message: {msg_dict}")

#         blob_url = msg_dict.get("data", {}).get("url", "")

#         blob_name = extract_blob_name_from_url(blob_url)

#         logging.info(f"Extracted blob name: {blob_name}")

#         json_data = download_blob_json(blob_name)

#         if not json_data:
#             raise Exception(
#                 f"Unable to download blob: {blob_name}"
#             )
        

#         logging.info(f"Starting chunk + embedding")

#         process_document_to_search(json_data)

    
#     except Exception as e:
#         logging.exception("Failed to parse Service Bus message.")





    
    

    

import asyncio, os, json, logging, sys, time, base64, mimetypes
from random import randint
from typing import Annotated
from urllib import response

from agent_framework import Agent, tool
from agent_framework.foundry import FoundryChatClient
from azure.identity import AzureCliCredential, DefaultAzureCredential
from pydantic import Field
from openai import AzureOpenAI, APITimeoutError, APIConnectionError, RateLimitError, InternalServerError

from dotenv import load_dotenv

from tenacity import retry, stop_after_attempt, retry_if_exception_type, wait_fixed, wait_exponential, before_sleep_log
from openai import APITimeoutError, APIConnectionError

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient, SearchIndexerClient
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
from typing import List
from rich import print as pprint
from rich.logging import RichHandler
from rich.table import Table
from rich.console import Console
from pathlib import Path
from zoneinfo import ZoneInfo

load_dotenv()

logger = logging.getLogger(__file__)
logger.setLevel(logging.INFO)

console_handler = RichHandler()
console_handler.setLevel(logging.INFO)

file_handler = logging.FileHandler("app.log", mode="a", encoding="utf-8")
file_handler.setLevel(logging.INFO)

formatter = logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s", 
    datefmt="%Y-%m-%d %H:%M:%S"
)

file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

console = Console()

AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")
AZURE_OPENAI_API_EMBEDDING_ENDPOINT = os.getenv("AZURE_OPENAI_API_EMBEDDING_ENDPOINT")
AZURE_OPENAI_API_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_API_EMBEDDING_DEPLOYMENT")
AZURE_OPENAI_API_DEPLOYMENT = os.getenv("AZURE_OPENAI_API_DEPLOYMENT")
AZURE_OPENAI_API_ENDPOINT = os.getenv("AZURE_OPENAI_API_ENDPOINT")

AZURE_AI_SEARCH_API_ENDPOINT = os.getenv("AZURE_AI_SEARCH_API_ENDPOINT")
AZURE_AI_SEARCH_API_KEY = os.getenv("AZURE_AI_SEARCH_API_KEY")

AZURE_FUNCTION_APP_URL = os.getenv("AZURE_FUNCTION_APP_URL")
AZURE_FUNCTION_APP_FOR_IMAGE_ANALYSIS_URL = os.getenv("AZURE_FUNCTION_APP_FOR_IMAGE_ANALYSIS_URL")

AZURE_STORAGE_CONNECTION_STRING = os.getenv("AZURE_STORAGE_CONNECTION_STRING")

client_embedding = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_API_EMBEDDING_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION
)

# client_chat = AzureOpenAI(
#     azure_endpoint="https://sh-ai-foundry-resource.openai.azure.com/",
#     api_key=AZURE_OPENAI_API_KEY,
#     api_version="2024-12-01-preview",
#     max_retries=0
# )

client_chat = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_API_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version="2024-12-01-preview",
    max_retries=0
)

service_endpoint = AZURE_AI_SEARCH_API_ENDPOINT
key = AZURE_AI_SEARCH_API_KEY
index_name = "azure-ai-search-index5"
index_vector_name = "azure-ai-search-vector-index5"
container_name = "my-container-sh5"

@retry(
        stop=stop_after_attempt(3), 
        # retry=retry_if_exception_type((APITimeoutError, APIConnectionError)),
        retry=retry_if_exception_type((APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)),
        # wait=wait_fixed(2)
        wait=wait_exponential(multiplier=1, min=2, max=10),
        before_sleep=before_sleep_log(
            logger, 
            logging.WARNING
        ),
        reraise=True
        )
def _explain_image_by_azure_openai():

    # try:
    #     image_path = Path.cwd() / "testtt.jpg"
    #     with open(image_path, "rb") as f:
    #         image_base64 = base64.b64encode(f.read()).decode("utf-8")

    #     response = client_chat.chat.completions.create(
    #         model=AZURE_OPENAI_API_DEPLOYMENT,
    #         messages=[
    #             {
    #                 "role": "system",
    #                 "content": (
    #                     "You are a helpful assistant that analyzes images and provides "
    #                     "clear, accurate, and concise descriptions. "
    #                     "Describe the key visual content, objects, text, and important context "
    #                     "in the image. Keep the entire response under 150 words."
    #                 )
    #             },
    #             {
    #                 "role": "user",
    #                 "content": [
    #                     {
    #                         "type": "text",
    #                         "text": "Please describe this image in details"
    #                     },
    #                     {
    #                         "type": "image_url",
    #                         "image_url": {
    #                             "url": f"data:image/png;base64,{image_base64}"
    #                         }
    #                     }
    #                 ]
    #             }
    #         ]
    #     )

    #     print(response.choices[0].message.content)

    # except Exception as e:
    #     logger.error(f"Error explaining image: {e}")
    #     pprint(f"[bold red]Error explaining image: {e}[/bold red]")

    print("Calling function...")

    image_path = Path.cwd() / "testtta.jpg"
    with open(image_path, "rb") as f:
        image_base64 = base64.b64encode(f.read()).decode("utf-8")

    response = client_chat.chat.completions.create(
        model=AZURE_OPENAI_API_DEPLOYMENT,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant that analyzes images and provides "
                    "clear, accurate, and concise descriptions. "
                    "Describe the key visual content, objects, text, and important context "
                    "in the image. Keep the entire response under 150 words."
                )
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Please describe this image in details"
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}"
                        }
                    }
                ]
            }
        ]
    )

    print(response.choices[0].message.content)

def test():

    try:
        description = _explain_image_by_azure_openai()

    except Exception as e:
        logger.error(f"Error explaining image: {e}")
        pprint(f"[bold red]Error explaining image: {e}[/bold red]")


def explain_image_by_azure_openai2():

    try:
        start_time = time.perf_counter()

        image_path = Path.cwd() / "sophia_enhancement.png"

        mime_type, _ = mimetypes.guess_type(image_path)

        if mime_type not in ["image/jpeg", "image/png"]:
            raise ValueError(
                f"Unsupported image type: {mime_type}. Only JPEG and PNG are supported."
            )

        pprint(f"[bold green]mime_type: {mime_type}[/bold green]")
        
        with open(image_path, "rb") as f:
            image_base64 = base64.b64encode(f.read()).decode("utf-8")

        read_time = time.perf_counter() - start_time
        logger.info(f"Time taken to read and encode image: {read_time:.2f} seconds")

        response = client_chat.chat.completions.create(
            model=AZURE_OPENAI_API_DEPLOYMENT,
            timeout=30,
            # max_retries=0,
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
                                "url": f"data:{mime_type};base64,{image_base64}"
                            }
                        }
                    ]
                }
            ]
        )

        end_time = time.perf_counter()

        print(f"API execution time: {end_time - start_time:.2f} seconds")

        print(response.choices[0].message.content)

    except Exception as e:
        end_time = time.perf_counter()

        print(f"API failed after: {end_time - start_time:.2f} seconds")
        logger.error(f"Error explaining image: {e}")
        pprint(f"[bold red]Error explaining image: {e}[/bold red]")

# def _embedding_image() -> List[float]:

#     image_path = Path.cwd() / "testtt.jpg"

#     try:
#         with open(image_path, "rb") as f:
#             image_base64 = base64.b64encode(f.read()).decode("utf-8")

#         response = client_embedding.embeddings.create(
#             input=f"data:image/jpeg;base64,{image_base64}",
#             model=AZURE_OPENAI_API_EMBEDDING_DEPLOYMENT
#         )

#         embedding_vector = response.data[0].embedding

#         print(f"Dimension of embedding vector: {len(embedding_vector)}")
#     except Exception as e:
#         print(f"Error generating embedding for image: {e}")




def print_search_results(results):
    table = Table(show_header=True, header_style="bold magenta", title="Search Results")
    table.add_column("Id", style="cyan", no_wrap=True)
    table.add_column("Title", style="magenta")
    table.add_column("Category", style="green")
    table.add_column("Content", style="white")
    table.add_column("Title_vector", style="yellow")
    table.add_column("Content_vector", style="yellow")

    for r in results:
        table.add_row(
            str(r.get("id","")),
            r.get("title",""),
            r.get("category",""),
            r.get("content","")[:100] + "..." if len(r.get("content","")) > 100 else r.get("content", ""),
            str(r.get("titleVector",""))[:10] + "..." if r.get("titleVector", "") else "",
            str(r.get("contentVector",""))[:10] + "..." if r.get("contentVector", "") else ""
        )

    console.print(table)

def _delete_index():

    try:
        with SearchIndexClient(service_endpoint, AzureKeyCredential(key)) as index_client:
            result = index_client.delete_index(index_name)
            logger.info(f"Index {index_name} deleted successfully.")
            pprint(f"[bold green]Index {index_name} deleted successfully.[/bold green]")
    except Exception as e:
        logger.error(f"Error deleting index {index_name}: {e}")
        pprint(f"[bold red]Error deleting index {index_name}: {e}[/bold red]")

def _create_index():

    try:
        fields = [
            SimpleField(name="id", type=SearchFieldDataType.String, key=True, filterable=True, sortable=True),
            SimpleField(name="filetype", type=SearchFieldDataType.String, filterable=True, sortable=True, facetable=True),
            SearchableField(name="url", type=SearchFieldDataType.String, filterable=True, sortable=True),
            SearchableField(name="filename", type=SearchFieldDataType.String, filterable=True, sortable=True),
            SearchableField(name="image_description", type=SearchFieldDataType.String, filterable=True),
            SearchableField(name="content", type=SearchFieldDataType.String)
        ]

        cors_options = CorsOptions(allowed_origins=["*"], max_age_in_seconds=60)

        index = SearchIndex(
            name=index_name,
            fields=fields,
            cors_options=cors_options
        )

        with SearchIndexClient(service_endpoint, AzureKeyCredential(key)) as index_client:
            index_client.create_index(index)
            logger.info(f"Index {index_name} created successfully.")
            pprint(f"[bold green]Index {index_name} created successfully.[/bold green]")
    except Exception as e:
        logger.error(f"Error creating index {index_name}: {e}")
        pprint(f"[bold red]Error creating index {index_name}: {e}[/bold red]")

def _create_vector_index():

    try:
        fields = [
            SimpleField(name="id", type=SearchFieldDataType.String, key=True, filterable=True, sortable=True),
            SimpleField(name="filetype", type=SearchFieldDataType.String, filterable=True, sortable=True, facetable=True),
            SimpleField(name="chunk_id", type=SearchFieldDataType.Int32, filterable=True, sortable=True),
            SearchableField(name="filename", type=SearchFieldDataType.String, filterable=True, sortable=True),
            SearchableField(name="url", type=SearchFieldDataType.String, filterable=True, sortable=True),
            SearchableField(name="timestamp", type=SearchFieldDataType.String, filterable=True, sortable=True),
            SearchableField(name="image_description", type=SearchFieldDataType.String),
            SearchableField(name="content", type=SearchFieldDataType.String),
            SearchField(
                name="contentVector",
                type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                searchable=True,
                vector_search_dimensions=1536,
                vector_search_profile_name="my-vector-search-profile"
            ),
            SearchField(
                name="imageVector",
                type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                searchable=True,
                vector_search_dimensions=1536,
                vector_search_profile_name="my-vector-search-profile"
            )
        ]

        vector_search = VectorSearch(
            profiles=[VectorSearchProfile(name="my-vector-search-profile", algorithm_configuration_name="my-hnsw-algorithm")],
            algorithms=[HnswAlgorithmConfiguration(name="my-hnsw-algorithm")]
        )

        scoring_profiles:List[ScoringProfile] = []
        scoring_profile = ScoringProfile(
            name="my-scoring-profile",
            text_weights=TextWeights(weights={"filename": 3})
        )

        scoring_profiles.append(scoring_profile)
        cors_options = CorsOptions(allowed_origins=["*"], max_age_in_seconds=60)

        semantic_config = SemanticConfiguration(
            name="my-semantic-config",
            prioritized_fields=SemanticPrioritizedFields(
                # title_field=SemanticField(field_name="filename"),
                # keywords_fields=[SemanticField(field_name="url")],
                content_fields=[SemanticField(field_name="filename")]
            )
        )

        semantic_search = SemanticSearch(
            configurations=[semantic_config]
        )

        with SearchIndexClient(service_endpoint, AzureKeyCredential(key)) as index_client:
            index = SearchIndex(
                name=index_vector_name,
                fields=fields,
                cors_options=cors_options,
                semantic_search=semantic_search,
                vector_search=vector_search
            )

            result = index_client.create_index(index)
            logger.info(f"Vector index {index_vector_name} created successfully.")
            pprint(f"[bold green]Vector index {index_vector_name} created successfully.[/bold green]")

    except Exception as e:
        logger.error(f"Error creating vector index {index_vector_name}: {e}")
        pprint(f"[bold red]Error creating vector index {index_vector_name}: {e}[/bold red]")

def _create_data_source_connection():

    try:
        container = SearchIndexerDataContainer(name=container_name)
        data_source_connection = SearchIndexerDataSourceConnection(
            name="azure-ai-search-datasource5",
            type="azureblob",
            connection_string=AZURE_STORAGE_CONNECTION_STRING,
            container=container
        )

        with SearchIndexerClient(service_endpoint, AzureKeyCredential(key)) as indexer_client:
            result = indexer_client.create_data_source_connection(data_source_connection)
            logger.info(f"Data source connection {data_source_connection.name} created successfully.")
            pprint(f"[bold green]Data source connection {data_source_connection.name} created successfully.[/bold green]")
    except Exception as e:
        logger.error(f"Error creating data sourceconnection '{data_source_connection.name}': {e}")
        pprint(f"[bold red]Error creating data source connection '{data_source_connection.name}': {e}[/bold red]")


def _create_skillset():

    try:
        id_input = InputFieldMappingEntry(name="id", source="/document/id")
        content_input = InputFieldMappingEntry(name="text", source="/document/content")
        url_input = InputFieldMappingEntry(name="url", source="/document/metadata_storage_path")
        filename_input = InputFieldMappingEntry(name="filename", source="/document/metadata_storage_name")
        filetype_input = InputFieldMappingEntry(name="filetype", source="/document/metadata_content_type")

        text_output = OutputFieldMappingEntry(name="text", target_name="text")

        # Analyze the Image
        text_input = InputFieldMappingEntry(name="text", source="/document/text")
        image_input = InputFieldMappingEntry(name="image", source="/document/normalized_images/*")
        image_description_output = OutputFieldMappingEntry(name="image_description", target_name="image_description")

        pdf_cracking_skill = WebApiSkill(
            name="pdf_cracking-skill",
            description="Extract text from PDF files using a web API",
            inputs=[content_input, url_input, filename_input, id_input],
            outputs=[text_output],
            context="/document",
            uri=AZURE_FUNCTION_APP_URL,
            timeout="PT230S"
        )

        image_analysis_skill = WebApiSkill(
            name="image_analysis-skill",
            description="Analyze uploaded image using GPT-5 multimodal capabilities",
            # inputs=[image_input],
            inputs=[text_input, url_input, filename_input, id_input, filetype_input, image_input],
            outputs=[image_description_output],
            context="/document/normalized_images/*",
            uri=AZURE_FUNCTION_APP_FOR_IMAGE_ANALYSIS_URL,
            timeout="PT230S"
        )

        skillset = SearchIndexerSkillset(
            name="pdf-cracking-and-image-analysis-skillset",
            skills=[pdf_cracking_skill, image_analysis_skill],
            description="Skillset to extract text from PDF files"
        )

        with SearchIndexerClient(service_endpoint, AzureKeyCredential(key)) as indexer_client:
            result = indexer_client.create_skillset(skillset)
            logger.info(f"Skillset {skillset.name} created successfully.")
            pprint(f"[bold green]Skillset {skillset.name} created successfully.[/bold green]")

    except Exception as e:
        logger.error(f"Error creating skillset {skillset.name}: {e}")
        pprint(f"[bold red]Error creating skillset {skillset.name}: {e}[/bold red]")


def _create_indexer():

    try:
        data_source_name = "azure-ai-search-datasource5"

        configuration = IndexingParametersConfiguration(
            # parsing_mode="jsonArray",
            # query_timeout="PT230S"
            parsing_mode="default",
            data_to_extract="contentAndMetadata",
            image_action="generateNormalizedImages"
        )

        parameters = IndexingParameters(
            configuration=configuration
        )

        indexer = SearchIndexer(
            name="pdf-cracking-and-image-analysis-indexer",
            data_source_name=data_source_name,
            target_index_name=index_name,
            skillset_name="pdf-cracking-and-image-analysis-skillset",
            # parameters=parameters,
            parameters=parameters,
            field_mappings=[
                FieldMapping(source_field_name="metadata_storage_path", target_field_name="url"),
                FieldMapping(source_field_name="metadata_storage_name", target_field_name="filename"),
                FieldMapping(source_field_name="metadata_content_type", target_field_name="filetype")
            ],
            output_field_mappings=[
                FieldMapping(source_field_name="/document/text", target_field_name="content"),
                # FieldMapping(source_field_name="/document/normalized_images/*/image_description", target_field_name="image_description")
                FieldMapping(source_field_name="/document/normalized_images/0/image_description", target_field_name="image_description")
            ]
        )

        with SearchIndexerClient(service_endpoint, AzureKeyCredential(key)) as indexer_client:
            result = indexer_client.create_indexer(indexer)
            logger.info(f"Indexer {indexer.name} created successfully.")
            pprint(f"[bold green]Indexer {indexer.name} created successfully.[/bold green]")

    except Exception as e:
        logger.error(f"Error creating indexer {indexer.name}: {e}")
        pprint(f"[bold red]Error creating indexer {indexer.name}: {e}[/bold red]")


def _export_embeddings_to_json():

    try:
        path = Path.cwd() / "text-sample.json"
        with open(path, "r", encoding="utf-8") as f:
            input_data = json.load(f)

            titles = [item["title"] for item in input_data]
            contents = [item["content"] for item in input_data]

            titles_response = client_embedding.embeddings.create(
                input=titles,
                model=AZURE_OPENAI_API_EMBEDDING_DEPLOYMENT
            )

            content_response = client_embedding.embeddings.create(
                input=contents,
                model=AZURE_OPENAI_API_EMBEDDING_DEPLOYMENT
            )

            for i, item in enumerate(input_data):
                # title = item["title"]
                # content = item["content"]
                item["titleVector"] = titles_response.data[i].embedding
                item["contentVector"] = content_response.data[i].embedding

            output_path = Path.cwd() / "text-sample-with-embeddings.json"
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(input_data, f, ensure_ascii=False, indent=4)
    except Exception as e:
        logger.error(f"Error exporting embeddings to JSON: {e}")
        pprint(f"[bold red]Error exporting embeddings to JSON: {e}[/bold red]")


def _upload_embeddings_to_index():

    try:
        output_path = Path.cwd() / "text-sample-with-embeddings.json"

        with open(output_path, "r", encoding="utf-8") as f:

            with open(output_path, "r", encoding="utf-8") as f:
                documents = json.load(f)

            with SearchClient(service_endpoint, index_name, AzureKeyCredential(key)) as search_client:
                result = search_client.upload_documents(documents=documents)
                logger.info(f"Uploaded {len(documents)} documents to index {index_name}")
                pprint(f"[green]Documents uploaded to index {index_name} successfully.[/green]")
    except Exception as e:
        logger.error(f"Error uploading embeddings to index {index_name}: {e}")
        pprint(f"[bold red]Error uploading embeddings to index {index_name}: {e}[/bold red]")

def _clear_index_documents_with_wait(batch_size=1000) -> None:

    try:
        with SearchClient(service_endpoint, "azure-ai-search-vector-index2", AzureKeyCredential(key)) as search_client:

            total_deleted = 0

            while True:
                results = list(search_client.search(
                    search_text="*",
                    select=["id"],
                    top=batch_size
                ))

                if not results:
                    break

                keys = [{"id": doc["id"]} for doc in results]

                search_client.delete_documents(documents=keys)

                total_deleted += len(keys)

                time.sleep(2)

            logger.info(f"Deleted {total_deleted} documents from index '{index_name}'.")
            pprint(f"[green]Deleted {total_deleted} documents from index '{index_name}' successfully.[/green]")

    except Exception as e:
        logger.error(f"Error clearing documents from index '{index_name}': {e}")
        pprint(f"[red]Error clearing documents from index '{index_name}': {e}[/red]")

def _search_index():

    try:
        query = "Sophia_enhancement的內容是什麼?"

        with SearchClient(service_endpoint, index_vector_name, AzureKeyCredential(key)) as search_client:
            results = search_client.search(
                search_text="sophia enhancement的內容是什麼?",
                top=2,
                select=[
                    "filename",
                    "content",
                    "image_description"
                ]
            )

            all_results = list(results)

            print(f"Found {len(all_results)} results")

            for result in all_results:
                print(f"Filename: {result.get('filename', '')}")
                print(f"Content: {result.get('content', '')}")
                print(f"Image Description: {result.get('image_description', '')}")
                print("-" * 40)

    except Exception as e:
        logger.error(f"Error searching index '{index_vector_name}': {e}")
        pprint(f"[red]Error searching index '{index_vector_name}': {e}[/red]")



if __name__ == "__main__":
    # _delete_index()
    # _create_index()
    # _create_data_source_connection()
    # _create_skillset()
    # _create_vector_index()
    # _create_indexer()
    # _clear_index_documents_with_wait(batch_size=1000)

    # _explain_image_by_azure_openai()
    # test()
    # explain_image_by_azure_openai2()
    # _embedding_image()
    _search_index()


"""
對，這個結果已經能確認了：你的 id 不是 random UUID，而是 Azure Blob Indexer 自動替你產生的穩定 Key。

你這筆：

"id": "aHR0cHM6Ly9ncmFwaHJhZ3ByYWN0aWNlYjQ4Yy5ibG9i..."

看起來就是由這個 Blob path：

https://graphragpracticeb48c.blob.core.windows.net/
my-container-sh3/
114年度資訊安全工程師能力鑑定簡章...
ca839810-b0f5-40b5-b905-0269ac8577b8
"""



    

    





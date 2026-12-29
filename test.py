from typing import Literal
from pydantic import BaseModel, Field

from openai import (
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
    InternalServerError
)


# ============================================================
# Structured Output
# ============================================================

class ImageKnowledgeResult(BaseModel):

    has_knowledge: bool = Field(
        description=(
            "Whether the image contains meaningful and retrievable "
            "knowledge that could help answer future RAG questions."
        )
    )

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
    ] = Field(
        description="The primary type of the image."
    )

    reason: str = Field(
        description=(
            "A short explanation of why the image contains "
            "or does not contain useful knowledge for RAG."
        )
    )

    description: str = Field(
        description=(
            "If has_knowledge is true, provide a detailed, factual, "
            "search-friendly image description between 150 and 200 words. "
            "If has_knowledge is false, this must be an empty string."
        )
    )


# ============================================================
# System Prompt
# ============================================================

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

Set has_knowledge=true when the image contains meaningful,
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

Set has_knowledge=false when the image provides little or no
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

If has_knowledge=false:

- description MUST be an empty string.
- Do NOT describe the image.
- Do NOT generate a caption.
- Do NOT summarize decorative content.

If has_knowledge=true:

Generate a detailed image description between 150 and 200 words.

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


# ============================================================
# Image Knowledge Analysis
# ============================================================

def analyze_image_knowledge(
    image_base64: str,
    filename: str,
    filetype: str
) -> ImageKnowledgeResult:

    supported_image_types = {
        "image/jpeg",
        "image/jpg",
        "image/png"
    }

    try:

        # --------------------------------------------------------
        # Validate input
        # --------------------------------------------------------

        normalized_filetype = (
            filetype
            .lower()
            .strip()
        )

        if normalized_filetype not in supported_image_types:

            raise ValueError(
                f"Unsupported image type: {filetype}"
            )

        if not image_base64:

            raise ValueError(
                "Image Base64 data is empty."
            )

        logging.info(
            f"[Image Knowledge Analysis] "
            f"Start analyzing image: "
            f"filename={filename}, "
            f"filetype={normalized_filetype}"
        )

        # --------------------------------------------------------
        # Structured Output
        # --------------------------------------------------------

        completion = (
            client_chat
            .beta
            .chat
            .completions
            .parse(
                model=AZURE_OPENAI_CHAT_DEPLOYMENT_NAME,

                timeout=60,

                messages=[
                    {
                        "role": "system",
                        "content":
                            IMAGE_KNOWLEDGE_SYSTEM_PROMPT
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
                                    "generate a detailed 150-200 word "
                                    "description optimized for future "
                                    "semantic and vector retrieval. "
                                    "If it does not contain useful "
                                    "knowledge, return an empty description."
                                )
                            },

                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": (
                                        f"data:"
                                        f"{normalized_filetype};"
                                        f"base64,"
                                        f"{image_base64}"
                                    )
                                }
                            }
                        ]
                    }
                ],

                response_format=ImageKnowledgeResult
            )
        )

        # --------------------------------------------------------
        # Get parsed structured result
        # --------------------------------------------------------

        message = completion.choices[0].message

        # --------------------------------------------------------
        # Model refusal
        # --------------------------------------------------------

        if getattr(message, "refusal", None):

            logging.warning(
                f"[Image Knowledge Analysis] "
                f"Model refused image analysis: "
                f"filename={filename}, "
                f"refusal={message.refusal}"
            )

            return ImageKnowledgeResult(
                has_knowledge=False,
                image_type="other",
                reason="Model refused to analyze the image.",
                description=""
            )

        result = message.parsed

        if result is None:

            raise ValueError(
                "Structured output returned no parsed result."
            )

        # --------------------------------------------------------
        # No Knowledge
        # --------------------------------------------------------

        if not result.has_knowledge:

            # Force description to empty
            result.description = ""

            logging.info(
                f"[Image Knowledge Analysis] "
                f"SKIP IMAGE: "
                f"filename={filename}, "
                f"image_type={result.image_type}, "
                f"reason={result.reason}"
            )

            return result

        # --------------------------------------------------------
        # Has Knowledge
        # --------------------------------------------------------

        description = result.description.strip()

        word_count = len(
            description.split()
        )

        logging.info(
            f"[Image Knowledge Analysis] "
            f"USEFUL IMAGE: "
            f"filename={filename}, "
            f"image_type={result.image_type}, "
            f"reason={result.reason}, "
            f"description_word_count={word_count}"
        )

        # --------------------------------------------------------
        # Description length validation
        # --------------------------------------------------------

        if word_count < 150:

            logging.warning(
                f"[Image Knowledge Analysis] "
                f"Description is shorter than expected: "
                f"filename={filename}, "
                f"word_count={word_count}"
            )

        elif word_count > 200:

            logging.warning(
                f"[Image Knowledge Analysis] "
                f"Description is longer than expected: "
                f"filename={filename}, "
                f"word_count={word_count}"
            )

        return result

    # ============================================================
    # Timeout
    # ============================================================

    except APITimeoutError as e:

        logging.exception(
            f"[Image Knowledge Analysis] "
            f"Timeout: "
            f"filename={filename}, "
            f"error={e}"
        )

        return ImageKnowledgeResult(
            has_knowledge=False,
            image_type="other",
            reason="Image analysis timed out.",
            description=""
        )

    # ============================================================
    # Rate Limit
    # ============================================================

    except RateLimitError as e:

        logging.exception(
            f"[Image Knowledge Analysis] "
            f"Rate limit: "
            f"filename={filename}, "
            f"error={e}"
        )

        return ImageKnowledgeResult(
            has_knowledge=False,
            image_type="other",
            reason="Image analysis was rate limited.",
            description=""
        )

    # ============================================================
    # Connection Error
    # ============================================================

    except APIConnectionError as e:

        logging.exception(
            f"[Image Knowledge Analysis] "
            f"Connection error: "
            f"filename={filename}, "
            f"error={e}"
        )

        return ImageKnowledgeResult(
            has_knowledge=False,
            image_type="other",
            reason="Unable to connect to image analysis service.",
            description=""
        )

    # ============================================================
    # Internal Server Error
    # ============================================================

    except InternalServerError as e:

        logging.exception(
            f"[Image Knowledge Analysis] "
            f"Server error: "
            f"filename={filename}, "
            f"error={e}"
        )

        return ImageKnowledgeResult(
            has_knowledge=False,
            image_type="other",
            reason="Image analysis service returned a server error.",
            description=""
        )

    # ============================================================
    # Other Error
    # ============================================================

    except Exception as e:

        logging.exception(
            f"[Image Knowledge Analysis] "
            f"Failed: "
            f"filename={filename}, "
            f"error={e}"
        )

        return ImageKnowledgeResult(
            has_knowledge=False,
            image_type="other",
            reason="Image analysis failed.",
            description=""
        )
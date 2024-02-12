#!/usr/bin/env python3

# =============================================================
# SkyLens AI - Enterprise Multimodal RAG Application
# =============================================================
#
# Features:
#
# • Hybrid Text + Image Retrieval
# • BioBERT Semantic Search
# • OpenCLIP Visual Search
# • ChromaDB Vector Database
# • Ollama-Based Reasoning
# • Retrieval-Augmented Generation (RAG)
# • GPU Acceleration
# • Enterprise Logging & Validation
#
# =============================================================

import os
import logging
import traceback

import torch
import numpy as np

from typing import (
    Dict,
    List,
    Optional
)

from PIL import Image

from chromadb import (
    PersistentClient
)

from sentence_transformers import (
    SentenceTransformer
)

from transformers import (
    CLIPProcessor,
    CLIPModel
)

from ollama import chat

# =============================================================
# LOGGING CONFIGURATION
# =============================================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(message)s"
    )
)

logger = logging.getLogger(
    "SkyLensAI"
)

# =============================================================
# DEVICE CONFIGURATION
# =============================================================

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

# =============================================================
# MODEL CONFIGURATION
# =============================================================

TEXT_EMBEDDING_MODEL = (
    "pritamdeka/"
    "BioBERT-mnli-snli-scinli-"
    "scitail-mednli-stsb"
)

IMAGE_EMBEDDING_MODEL = (
    "openai/clip-vit-base-patch32"
)

OLLAMA_MODEL = "idefics2"

# =============================================================
# CHROMADB CONFIGURATION
# =============================================================

VECTOR_DB_PATH = "../output_db"

TEXT_COLLECTION_NAME = (
    "enterprise_text_collection"
)

IMAGE_COLLECTION_NAME = (
    "enterprise_image_collection"
)

# =============================================================
# LOAD TEXT MODEL
# =============================================================

logger.info(
    "Loading BioBERT semantic encoder..."
)

text_model = SentenceTransformer(
    TEXT_EMBEDDING_MODEL,
    device=DEVICE
)

logger.info(
    "BioBERT model loaded successfully."
)

# =============================================================
# LOAD CLIP MODEL
# =============================================================

logger.info(
    "Loading OpenCLIP image encoder..."
)

clip_model = (
    CLIPModel.from_pretrained(
        IMAGE_EMBEDDING_MODEL
    ).to(DEVICE)
)

clip_processor = (
    CLIPProcessor.from_pretrained(
        IMAGE_EMBEDDING_MODEL
    )
)

logger.info(
    "OpenCLIP model loaded successfully."
)

# =============================================================
# CONNECT TO CHROMADB
# =============================================================

logger.info(
    "Connecting to ChromaDB..."
)

client = PersistentClient(
    path=VECTOR_DB_PATH
)

text_collection = (
    client.get_collection(
        TEXT_COLLECTION_NAME
    )
)

image_collection = (
    client.get_collection(
        IMAGE_COLLECTION_NAME
    )
)

logger.info(
    "Connected to vector collections."
)

# =============================================================
# TEXT EMBEDDING
# =============================================================

def embed_text(

    query_text: str

):

    embedding = text_model.encode(
        [query_text],
        convert_to_numpy=True
    )[0]

    return embedding

# =============================================================
# IMAGE EMBEDDING
# =============================================================

def embed_image(

    image: Image.Image

):

    inputs = clip_processor(
        images=image,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():

        image_embedding = (
            clip_model.get_image_features(
                **inputs
            )
        )

        image_embedding = (
            image_embedding
            / image_embedding.norm(
                p=2,
                dim=-1,
                keepdim=True
            )
        )

    return (
        image_embedding
        .cpu()
        .numpy()[0]
    )

# =============================================================
# TEXT TO IMAGE EMBEDDING
# =============================================================

def embed_text_for_image_search(

    query_text: str

):

    inputs = clip_processor(
        text=[query_text],
        return_tensors="pt",
        padding=True
    ).to(DEVICE)

    with torch.no_grad():

        text_features = (
            clip_model.get_text_features(
                **inputs
            )
        )

        text_features = (
            text_features
            / text_features.norm(
                p=2,
                dim=-1,
                keepdim=True
            )
        )

    return (
        text_features
        .cpu()
        .numpy()[0]
    )

# =============================================================
# HYBRID RETRIEVAL
# =============================================================

def retrieve_context(

    query_text: Optional[str] = None,
    query_image: Optional[Image.Image] = None,
    top_k: int = 5

):

    logger.info(
        "Starting hybrid retrieval..."
    )

    results = {
        "text": [],
        "images": []
    }

    try:

        # =====================================================
        # TEXT QUERY
        # =====================================================

        if query_text:

            logger.info(
                "Running semantic text retrieval..."
            )

            text_embedding = embed_text(
                query_text
            )

            text_results = (
                text_collection.query(
                    query_embeddings=[
                        text_embedding.tolist()
                    ],
                    n_results=top_k
                )
            )

            documents = text_results.get(
                "documents",
                [[]]
            )[0]

            metadatas = text_results.get(
                "metadatas",
                [[]]
            )[0]

            distances = text_results.get(
                "distances",
                [[]]
            )[0]

            for document, metadata, score in zip(
                documents,
                metadatas,
                distances
            ):

                results["text"].append(
                    {
                        "document": document,
                        "metadata": metadata,
                        "score": score
                    }
                )

            logger.info(
                f"Retrieved "
                f"{len(results['text'])} "
                f"text results."
            )

            # =================================================
            # TEXT -> IMAGE SEARCH
            # =================================================

            logger.info(
                "Running CLIP image retrieval "
                "using text query..."
            )

            image_query_embedding = (
                embed_text_for_image_search(
                    query_text
                )
            )

            image_results = (
                image_collection.query(
                    query_embeddings=[
                        image_query_embedding.tolist()
                    ],
                    n_results=top_k
                )
            )

            image_metadatas = (
                image_results.get(
                    "metadatas",
                    [[]]
                )[0]
            )

            image_distances = (
                image_results.get(
                    "distances",
                    [[]]
                )[0]
            )

            for metadata, score in zip(
                image_metadatas,
                image_distances
            ):

                results["images"].append(
                    {
                        "metadata": metadata,
                        "score": score
                    }
                )

            logger.info(
                f"Retrieved "
                f"{len(results['images'])} "
                f"image results."
            )

        # =====================================================
        # IMAGE QUERY
        # =====================================================

        elif query_image:

            logger.info(
                "Running image similarity retrieval..."
            )

            image_embedding = embed_image(
                query_image
            )

            image_results = (
                image_collection.query(
                    query_embeddings=[
                        image_embedding.tolist()
                    ],
                    n_results=top_k
                )
            )

            image_metadatas = (
                image_results.get(
                    "metadatas",
                    [[]]
                )[0]
            )

            image_distances = (
                image_results.get(
                    "distances",
                    [[]]
                )[0]
            )

            for metadata, score in zip(
                image_metadatas,
                image_distances
            ):

                results["images"].append(
                    {
                        "metadata": metadata,
                        "score": score
                    }
                )

            logger.info(
                f"Retrieved "
                f"{len(results['images'])} "
                f"image results."
            )

    except Exception as error:

        logger.error(
            f"Hybrid retrieval failed.\n"
            f"Reason: {error}"
        )

        traceback.print_exc()

    return results

# =============================================================
# CONTEXT BUILDER
# =============================================================

def build_context(

    retrieved_results

):

    context_blocks = []

    # =========================================================
    # TEXT CONTEXT
    # =========================================================

    for item in retrieved_results["text"]:

        metadata = item.get(
            "metadata",
            {}
        )

        document = item.get(
            "document",
            ""
        )

        section = metadata.get(
            "section_title",
            "Unknown Section"
        )

        source = metadata.get(
            "source_file",
            "Unknown Source"
        )

        page_number = metadata.get(
            "page_number",
            "N/A"
        )

        block = (
            f"[TEXT SOURCE]\n"
            f"Source: {source}\n"
            f"Section: {section}\n"
            f"Page: {page_number}\n"
            f"Content:\n"
            f"{document[:1200]}\n"
        )

        context_blocks.append(block)

    # =========================================================
    # IMAGE CONTEXT
    # =========================================================

    for item in retrieved_results["images"]:

        metadata = item.get(
            "metadata",
            {}
        )

        image_path = metadata.get(
            "image_path",
            "Unknown"
        )

        image_description = metadata.get(
            "text_description",
            ""
        )

        source = metadata.get(
            "source_file",
            "Unknown Source"
        )

        page_number = metadata.get(
            "page_number",
            "N/A"
        )

        block = (
            f"[IMAGE SOURCE]\n"
            f"Source: {source}\n"
            f"Page: {page_number}\n"
            f"Image Path: {image_path}\n"
            f"Description:\n"
            f"{image_description[:800]}\n"
        )

        context_blocks.append(block)

    return "\n\n".join(
        context_blocks
    )

# =============================================================
# OLLAMA REASONING
# =============================================================

def reason_with_ollama(

    query: str,
    retrieved_context: str

):

    logger.info(
        "Generating response with Ollama..."
    )

    prompt = f"""
You are SkyLens AI, an enterprise multimodal reasoning assistant.

Rules:

- Use ONLY the retrieved knowledge context
- Avoid hallucinations
- Provide technically accurate reasoning
- If evidence is insufficient, clearly say so
- Structure the answer professionally

=================================================
USER QUERY
=================================================

{query}

=================================================
RETRIEVED KNOWLEDGE CONTEXT
=================================================

{retrieved_context}

=================================================
TASK
=================================================

Provide:

1. Summary
2. Key Findings
3. Technical Analysis
4. Recommendations
5. Supporting Evidence

"""

    response = chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    final_answer = (
        response["message"]["content"]
    )

    return final_answer

# =============================================================
# MAIN PIPELINE
# =============================================================

def run_pipeline(

    query_text: Optional[str] = None,
    query_image: Optional[Image.Image] = None

):

    logger.info(
        "================================================="
    )

    logger.info(
        " SkyLens AI Pipeline Started "
    )

    logger.info(
        "================================================="
    )

    # =========================================================
    # VALIDATION
    # =========================================================

    if not query_text and not query_image:

        raise ValueError(
            "Either query_text or query_image "
            "must be provided."
        )

    # =========================================================
    # RETRIEVAL
    # =========================================================

    retrieved_results = retrieve_context(
        query_text=query_text,
        query_image=query_image
    )

    # =========================================================
    # CONTEXT BUILDING
    # =========================================================

    retrieved_context = build_context(
        retrieved_results
    )

    # =========================================================
    # REASONING
    # =========================================================

    query_for_reasoning = (
        query_text
        if query_text
        else "Analyze uploaded image."
    )

    final_answer = reason_with_ollama(
        query_for_reasoning,
        retrieved_context
    )

    logger.info(
        "Pipeline execution completed."
    )

    return (
        final_answer,
        retrieved_results
    )

# =============================================================
# CLI TEST MODE
# =============================================================

if __name__ == "__main__":

    print("\n=================================================")
    print(" SkyLens AI - Interactive CLI ")
    print("=================================================\n")

    user_query = input(
        "Enter your query: "
    ).strip()

    try:

        answer, retrieval = run_pipeline(
            query_text=user_query
        )

        print(
            "\n================================================="
        )

        print(
            " SkyLens AI - Final Response "
        )

        print(
            "=================================================\n"
        )

        print(answer)

    except Exception as error:

        logger.error(
            f"Application failed.\n"
            f"Reason: {error}"
        )
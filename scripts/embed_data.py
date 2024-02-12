#!/usr/bin/env python3

# =============================================================
# SkyLens AI - Enterprise Embedding Pipeline
# =============================================================
#
# Multimodal Embedding System
#
# Features:
#
# • Semantic Text Embeddings
# • OpenCLIP Image Embeddings
# • ChromaDB Persistent Storage
# • Hybrid Retrieval Support
# • Batch Processing
# • CUDA OOM Recovery
# • Robust Image Path Resolution
# • Enterprise Vector Search
#
# =============================================================

import os
import json
import uuid
import time
import logging

from pathlib import Path
from typing import (
    List,
    Optional
)

import numpy as np

from PIL import (
    Image,
    ImageFile
)

from tqdm import tqdm
from loguru import logger

import torch
import chromadb

from sentence_transformers import (
    SentenceTransformer
)

from transformers import (
    CLIPProcessor,
    CLIPModel
)

# =============================================================
# IMAGE SETTINGS
# =============================================================

ImageFile.LOAD_TRUNCATED_IMAGES = True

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

TEXT_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

IMAGE_MODEL_NAME = (
    "openai/clip-vit-base-patch32"
)

# =============================================================
# DATA PATHS
# =============================================================

INPUT_DATA_PATH = "../input_data"

OUTPUT_DB_PATH = "../output_db"

# =============================================================
# CHROMADB COLLECTIONS
# =============================================================

TEXT_COLLECTION_NAME = (
    "enterprise_text_collection"
)

IMAGE_COLLECTION_NAME = (
    "enterprise_image_collection"
)

# =============================================================
# BATCH SETTINGS
# =============================================================

TEXT_BATCH_SIZE = 32

IMAGE_BATCH_SIZE = 16

DATABASE_WRITE_CHUNK = 2048

# =============================================================
# COLLECTION BEHAVIOR
# =============================================================

RESET_EXISTING_COLLECTIONS = True

# =============================================================
# LOGGING
# =============================================================

logger.remove()

logger.add(
    lambda message: print(message, end=""),
    level="INFO"
)

# =============================================================
# LOAD MODELS
# =============================================================

def load_models():

    logger.info(
        "Loading semantic text encoder..."
    )

    text_model = SentenceTransformer(
        TEXT_MODEL_NAME,
        device=DEVICE
    )

    logger.info(
        "Loading OpenCLIP image encoder..."
    )

    clip_model = CLIPModel.from_pretrained(
        IMAGE_MODEL_NAME
    ).to(DEVICE)

    clip_processor = (
        CLIPProcessor.from_pretrained(
            IMAGE_MODEL_NAME
        )
    )

    logger.info(
        f"Models loaded successfully on "
        f"{DEVICE}."
    )

    return (
        text_model,
        clip_model,
        clip_processor
    )

# =============================================================
# IMAGE PATH RESOLUTION
# =============================================================

def resolve_image_path(

    image_metadata_path: str,
    book_path: str

) -> Optional[str]:

    if not image_metadata_path:

        return None

    path_object = Path(
        image_metadata_path
    )

    candidate_paths = []

    # =========================================================
    # ABSOLUTE PATH
    # =========================================================

    if path_object.is_absolute():

        candidate_paths.append(
            path_object
        )

    # =========================================================
    # BOOK DIRECTORY
    # =========================================================

    candidate_paths.append(
        Path(book_path)
        / image_metadata_path
    )

    candidate_paths.append(
        Path(book_path)
        / path_object.name
    )

    # =========================================================
    # COMMON IMAGE DIRECTORIES
    # =========================================================

    candidate_paths.append(
        Path(book_path)
        / "images"
        / path_object.name
    )

    candidate_paths.append(
        Path(book_path)
        / "figures"
        / path_object.name
    )

    # =========================================================
    # GLOBAL INPUT DIRECTORY
    # =========================================================

    candidate_paths.append(
        Path(INPUT_DATA_PATH)
        / path_object.name
    )

    candidate_paths.append(
        Path(INPUT_DATA_PATH)
        / image_metadata_path
    )

    # =========================================================
    # VALIDATION
    # =========================================================

    for candidate in candidate_paths:

        try:

            if candidate.exists():

                return str(
                    candidate.resolve()
                )

        except Exception:
            continue

    return None

# =============================================================
# IMAGE EMBEDDING PIPELINE
# =============================================================

def generate_image_embeddings(

    image_paths: List[str],
    clip_model: CLIPModel,
    clip_processor: CLIPProcessor,
    initial_batch_size: int = IMAGE_BATCH_SIZE

):

    device = next(
        clip_model.parameters()
    ).device

    embeddings = []

    total_images = len(image_paths)

    if total_images == 0:

        return np.zeros(
            (0, 512),
            dtype=np.float32
        )

    batch_size = initial_batch_size

    index = 0

    while index < total_images:

        batch_end = min(
            index + batch_size,
            total_images
        )

        batch_paths = image_paths[
            index:batch_end
        ]

        pil_images = []

        for image_path in batch_paths:

            try:

                image = (
                    Image.open(image_path)
                    .convert("RGB")
                )

                pil_images.append(image)

            except Exception as error:

                logger.warning(
                    f"Failed to open image: "
                    f"{image_path}\n"
                    f"Reason: {error}"
                )

        if len(pil_images) == 0:

            index = batch_end
            continue

        try:

            inputs = clip_processor(
                images=pil_images,
                return_tensors="pt",
                padding=True
            ).to(device)

            with torch.no_grad():

                outputs = (
                    clip_model.get_image_features(
                        **inputs
                    )
                )

                outputs = (
                    outputs
                    / outputs.norm(
                        p=2,
                        dim=-1,
                        keepdim=True
                    )
                )

                outputs_np = (
                    outputs.cpu().numpy()
                )

            for embedding in outputs_np:

                embeddings.append(
                    embedding
                )

            for image in pil_images:

                try:

                    image.close()

                except Exception:
                    pass

            index = batch_end

        # =====================================================
        # CUDA OOM HANDLER
        # =====================================================

        except torch.cuda.OutOfMemoryError:

            logger.warning(
                f"CUDA OOM detected "
                f"with batch size {batch_size}."
            )

            torch.cuda.empty_cache()

            for image in pil_images:

                try:

                    image.close()

                except Exception:
                    pass

            if batch_size <= 1:

                raise RuntimeError(
                    "Image embedding failed even "
                    "with batch size 1."
                )

            batch_size = max(
                1,
                batch_size // 2
            )

            logger.info(
                f"Retrying with batch size "
                f"{batch_size}."
            )

            time.sleep(0.5)

        # =====================================================
        # FALLBACK SINGLE IMAGE ENCODING
        # =====================================================

        except Exception as error:

            logger.warning(
                f"Batch image encoding failed.\n"
                f"Reason: {error}"
            )

            for image_path in batch_paths:

                try:

                    image = (
                        Image.open(image_path)
                        .convert("RGB")
                    )

                    inputs = clip_processor(
                        images=image,
                        return_tensors="pt"
                    ).to(device)

                    with torch.no_grad():

                        outputs = (
                            clip_model.get_image_features(
                                **inputs
                            )
                        )

                        outputs = (
                            outputs
                            / outputs.norm(
                                p=2,
                                dim=-1,
                                keepdim=True
                            )
                        )

                    embeddings.append(
                        outputs.cpu().numpy()[0]
                    )

                    image.close()

                except Exception as single_error:

                    logger.warning(
                        f"Single image fallback failed "
                        f"for {image_path}.\n"
                        f"Reason: {single_error}"
                    )

            index = batch_end

    if len(embeddings) == 0:

        return np.zeros(
            (0, 512),
            dtype=np.float32
        )

    return np.vstack(embeddings)

# =============================================================
# INITIALIZE CHROMADB
# =============================================================

def initialize_chromadb(

    persist_directory: str

):

    client = chromadb.PersistentClient(
        path=persist_directory
    )

    existing_collections = [

        collection.name
        for collection
        in client.list_collections()
    ]

    # =========================================================
    # RESET EXISTING COLLECTIONS
    # =========================================================

    if RESET_EXISTING_COLLECTIONS:

        for collection_name in [

            TEXT_COLLECTION_NAME,
            IMAGE_COLLECTION_NAME
        ]:

            if collection_name in existing_collections:

                logger.info(
                    f"Deleting collection: "
                    f"{collection_name}"
                )

                client.delete_collection(
                    name=collection_name
                )

    # =========================================================
    # CREATE COLLECTIONS
    # =========================================================

    text_collection = (
        client.get_or_create_collection(
            name=TEXT_COLLECTION_NAME
        )
    )

    image_collection = (
        client.get_or_create_collection(
            name=IMAGE_COLLECTION_NAME
        )
    )

    logger.info(
        "ChromaDB collections initialized."
    )

    return (
        client,
        text_collection,
        image_collection
    )

# =============================================================
# MAIN EMBEDDING PIPELINE
# =============================================================

def process_and_embed():

    logger.info(
        "================================================="
    )

    logger.info(
        " SkyLens AI Embedding Pipeline Started "
    )

    logger.info(
        "================================================="
    )

    # =========================================================
    # LOAD MODELS
    # =========================================================

    (
        text_model,
        clip_model,
        clip_processor
    ) = load_models()

    # =========================================================
    # INITIALIZE DATABASE
    # =========================================================

    (
        client,
        text_collection,
        image_collection
    ) = initialize_chromadb(
        OUTPUT_DB_PATH
    )

    total_vectors_added = 0

    # =========================================================
    # DISCOVER BOOK DIRECTORIES
    # =========================================================

    book_directories = [

        directory

        for directory
        in sorted(os.listdir(INPUT_DATA_PATH))

        if os.path.isdir(
            os.path.join(
                INPUT_DATA_PATH,
                directory
            )
        )
    ]

    # =========================================================
    # PROCESS EACH BOOK
    # =========================================================

    for book_directory in book_directories:

        book_path = os.path.join(
            INPUT_DATA_PATH,
            book_directory
        )

        jsonl_path = os.path.join(
            book_path,
            "structured_output.jsonl"
        )

        if not os.path.exists(jsonl_path):

            logger.warning(
                f"No structured_output.jsonl "
                f"found for {book_directory}."
            )

            continue

        logger.info(
            f"Processing book: "
            f"{book_directory}"
        )

        text_documents = []
        text_metadatas = []
        text_ids = []

        image_paths = []
        image_metadatas = []
        image_ids = []

        current_section = "General"

        # =====================================================
        # PARSE JSONL FILE
        # =====================================================

        with open(
            jsonl_path,
            "r",
            encoding="utf-8"
        ) as file:

            for raw_line in file:

                try:

                    data = json.loads(
                        raw_line
                    )

                except Exception:
                    continue

                element_type = (
                    data.get("type", "")
                )

                text_content = (
                    data.get("text") or ""
                ).strip()

                metadata = (
                    data.get("metadata") or {}
                )

                # =================================================
                # TRACK SECTION TITLES
                # =================================================

                if (
                    element_type == "Title"
                    and text_content
                ):

                    current_section = (
                        text_content
                    )

                # =================================================
                # TEXT ELEMENTS
                # =================================================

                if element_type in [

                    "NarrativeText",
                    "ListItem",
                    "UncategorizedText",
                    "Table",
                    "FigureCaption",
                    "Title"
                ]:

                    if text_content:

                        text_documents.append(
                            text_content
                        )

                        text_metadatas.append(
                            {
                                "content_type": "text",
                                "element_type": element_type,
                                "section_title": current_section,
                                "source_file": book_directory,
                                "page_number": int(
                                    metadata.get(
                                        "page_number",
                                        0
                                    )
                                )
                            }
                        )

                        text_ids.append(
                            f"text_{uuid.uuid4()}"
                        )

                # =================================================
                # IMAGE ELEMENTS
                # =================================================

                elif element_type == "Image":

                    image_metadata_path = (

                        metadata.get("image_path")
                        or metadata.get("path")
                        or ""
                    )

                    resolved_path = (
                        resolve_image_path(
                            image_metadata_path,
                            book_path
                        )
                    )

                    if not resolved_path:

                        continue

                    image_paths.append(
                        resolved_path
                    )

                    image_metadatas.append(
                        {
                            "content_type": "image",
                            "section_title": current_section,
                            "source_file": book_directory,
                            "page_number": int(
                                metadata.get(
                                    "page_number",
                                    0
                                )
                            ),
                            "text_description": text_content,
                            "image_path": resolved_path
                        }
                    )

                    image_ids.append(
                        f"image_{uuid.uuid4()}"
                    )

        logger.info(
            f"Collected "
            f"{len(text_documents)} text entries "
            f"and "
            f"{len(image_paths)} images."
        )

        # =====================================================
        # TEXT EMBEDDINGS
        # =====================================================

        if text_documents:

            logger.info(
                f"Generating text embeddings..."
            )

            text_embeddings = (
                text_model.encode(
                    text_documents,
                    batch_size=TEXT_BATCH_SIZE,
                    show_progress_bar=True,
                    convert_to_numpy=True
                )
            )

            for start_index in range(

                0,
                len(text_ids),
                DATABASE_WRITE_CHUNK
            ):

                end_index = (
                    start_index
                    + DATABASE_WRITE_CHUNK
                )

                text_collection.add(
                    ids=text_ids[
                        start_index:end_index
                    ],
                    embeddings=text_embeddings[
                        start_index:end_index
                    ].tolist(),
                    metadatas=text_metadatas[
                        start_index:end_index
                    ],
                    documents=text_documents[
                        start_index:end_index
                    ]
                )

                total_vectors_added += len(
                    text_ids[
                        start_index:end_index
                    ]
                )

            logger.info(
                f"Inserted "
                f"{len(text_ids)} "
                f"text embeddings."
            )

        # =====================================================
        # IMAGE EMBEDDINGS
        # =====================================================

        if image_paths:

            logger.info(
                "Generating image embeddings..."
            )

            try:

                image_embeddings = (
                    generate_image_embeddings(
                        image_paths,
                        clip_model,
                        clip_processor
                    )
                )

            except Exception as error:

                logger.error(
                    f"Image embedding failed.\n"
                    f"Reason: {error}"
                )

                image_embeddings = np.zeros(
                    (0, 512),
                    dtype=np.float32
                )

            # =================================================
            # ALIGN VECTOR COUNTS
            # =================================================

            if (
                image_embeddings.shape[0]
                != len(image_ids)
            ):

                minimum_length = min(
                    image_embeddings.shape[0],
                    len(image_ids)
                )

                logger.warning(
                    f"Embedding count mismatch. "
                    f"Truncating to {minimum_length}."
                )

                image_embeddings = (
                    image_embeddings[
                        :minimum_length
                    ]
                )

                image_ids = image_ids[
                    :minimum_length
                ]

                image_metadatas = (
                    image_metadatas[
                        :minimum_length
                    ]
                )

            # =================================================
            # INSERT IMAGE EMBEDDINGS
            # =================================================

            for start_index in range(

                0,
                len(image_ids),
                DATABASE_WRITE_CHUNK
            ):

                end_index = (
                    start_index
                    + DATABASE_WRITE_CHUNK
                )

                current_metadatas = (
                    image_metadatas[
                        start_index:end_index
                    ]
                )

                image_collection.add(
                    ids=image_ids[
                        start_index:end_index
                    ],
                    embeddings=image_embeddings[
                        start_index:end_index
                    ].tolist(),
                    metadatas=current_metadatas,
                    documents=[

                        metadata.get(
                            "text_description"
                        )
                        or "[IMAGE]"

                        for metadata
                        in current_metadatas
                    ]
                )

                total_vectors_added += len(
                    image_ids[
                        start_index:end_index
                    ]
                )

            logger.info(
                f"Inserted "
                f"{len(image_ids)} "
                f"image embeddings."
            )

        logger.info(
            f"Finished processing: "
            f"{book_directory}"
        )

    # =========================================================
    # FINAL SUMMARY
    # =========================================================

    logger.success(
        "================================================="
    )

    logger.success(
        f" Total vectors indexed: "
        f"{total_vectors_added} "
    )

    logger.success(
        "================================================="
    )

    logger.info(
        f"Text Collection Count: "
        f"{text_collection.count()}"
    )

    logger.info(
        f"Image Collection Count: "
        f"{image_collection.count()}"
    )

    return (
        text_model,
        clip_model,
        clip_processor,
        client,
        text_collection,
        image_collection
    )

# =============================================================
# HYBRID RETRIEVAL
# =============================================================

def hybrid_retrieval(

    query_text: str,
    text_model,
    clip_model,
    clip_processor,
    text_collection,
    image_collection,
    top_k_text: int = 5,
    top_k_image: int = 5

):

    # =========================================================
    # TEXT RETRIEVAL
    # =========================================================

    text_query_embedding = (
        text_model.encode(
            [query_text],
            convert_to_numpy=True
        )
    )

    text_results = text_collection.query(
        query_embeddings=text_query_embedding,
        n_results=top_k_text
    )

    # =========================================================
    # IMAGE RETRIEVAL
    # =========================================================

    device = next(
        clip_model.parameters()
    ).device

    inputs = clip_processor(
        text=[query_text],
        return_tensors="pt",
        padding=True
    ).to(device)

    with torch.no_grad():

        image_query_embedding = (
            clip_model.get_text_features(
                **inputs
            )
        )

        image_query_embedding = (
            image_query_embedding
            / image_query_embedding.norm(
                p=2,
                dim=-1,
                keepdim=True
            )
        )

        image_query_embedding = (
            image_query_embedding
            .cpu()
            .numpy()
        )

    image_results = image_collection.query(
        query_embeddings=image_query_embedding,
        n_results=top_k_image
    )

    return {
        "text_results": text_results,
        "image_results": image_results
    }

# =============================================================
# ENTRY POINT
# =============================================================

if __name__ == "__main__":

    start_time = time.time()

    try:

        (
            text_model,
            clip_model,
            clip_processor,
            client,
            text_collection,
            image_collection
        ) = process_and_embed()

    except Exception as error:

        logger.error(
            f"Critical embedding pipeline failure.\n"
            f"Reason: {error}"
        )

        raise

    total_runtime = (
        time.time() - start_time
    )

    logger.info(
        f"Embedding pipeline completed in "
        f"{total_runtime:.1f} seconds."
    )

    logger.info(
        "SkyLens AI embedding system ready."
    )
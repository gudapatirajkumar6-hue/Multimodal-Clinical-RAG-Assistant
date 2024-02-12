#!/usr/bin/env python3

# =============================================================
# SkyLens AI - Multimodal Retrieval & Reasoning Pipeline
# =============================================================
#
# Enterprise Multimodal RAG Pipeline
#
# Features:
#
# • IDEFICS2 multimodal inference
# • Semantic text retrieval
# • Visual similarity retrieval
# • ChromaDB vector search
# • OpenCLIP image embeddings
# • MiniLM semantic embeddings
# • Retrieval-grounded prompting
# • Interactive multimodal reasoning
#
# =============================================================

import os
import sys
import time
import torch
import chromadb
import open_clip
import numpy as np

from PIL import Image
from loguru import logger

from typing import (
    List,
    Tuple,
    Optional
)

from sentence_transformers import (
    SentenceTransformer
)

from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText
)

# =============================================================
# CONFIGURATION
# =============================================================

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

logger.remove()

logger.add(
    sys.stdout,
    level="INFO",
    colorize=True
)

# =============================================================
# MODEL CONFIGURATION
# =============================================================

LOCAL_MODEL_PATH = (
    "/teamspace/studios/this_studio/.cache/huggingface/hub/"
    "models--HuggingFaceM4--idefics2-8b/snapshots/"
    "2c42686c57fe21cf0348c9ce1077d094b72e7698"
)

# =============================================================
# DATABASE CONFIGURATION
# =============================================================

COLLECTION_NAME = (
    "enterprise_multimodal_knowledge_base"
)

DB_PATH = "../output_db"

# =============================================================
# RETRIEVAL SETTINGS
# =============================================================

TEXT_TOP_K = 5
IMAGE_TOP_K = 5

MAX_NEW_TOKENS = 600

# =============================================================
# LOAD MULTIMODAL MODEL
# =============================================================

def load_multimodal_model(
    local_path: str
):

    logger.info(
        "Loading IDEFICS2 multimodal model..."
    )

    try:

        processor = (
            AutoProcessor.from_pretrained(
                local_path,
                local_files_only=True
            )
        )

        model = (
            AutoModelForImageTextToText
            .from_pretrained(
                local_path,
                local_files_only=True,
                torch_dtype=torch.float16,
                device_map="auto"
            )
        )

        logger.info(
            "IDEFICS2 model loaded "
            "from local cache."
        )

        return processor, model, True

    except Exception as local_error:

        logger.warning(
            f"Local model loading failed.\n"
            f"Reason: {local_error}"
        )

        logger.info(
            "Attempting remote HuggingFace load..."
        )

        processor = (
            AutoProcessor.from_pretrained(
                "HuggingFaceM4/idefics2-8b"
            )
        )

        model = (
            AutoModelForImageTextToText
            .from_pretrained(
                "HuggingFaceM4/idefics2-8b",
                torch_dtype=torch.float16,
                device_map="auto"
            )
        )

        logger.info(
            "IDEFICS2 model loaded "
            "from HuggingFace Hub."
        )

        return processor, model, False

# =============================================================
# LOAD RETRIEVAL MODELS
# =============================================================

def load_retrieval_engine():

    logger.info(
        "Loading semantic retrieval models..."
    )

    text_encoder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device=DEVICE
    )

    (
        clip_model,
        clip_preprocess_train,
        clip_preprocess_val
    ) = open_clip.create_model_and_transforms(
        "ViT-B-32",
        pretrained="openai"
    )

    clip_tokenizer = (
        open_clip.get_tokenizer(
            "ViT-B-32"
        )
    )

    clip_model = (
        clip_model
        .to(DEVICE)
        .eval()
    )

    logger.info(
        "Retrieval models loaded successfully."
    )

    return (
        text_encoder,
        clip_model,
        clip_tokenizer,
        clip_preprocess_train
    )

# =============================================================
# CONNECT TO CHROMADB
# =============================================================

def connect_vector_database(

    db_path: str = DB_PATH

):

    logger.info(
        f"Connecting to ChromaDB: {db_path}"
    )

    client = chromadb.PersistentClient(
        path=db_path
    )

    available_collections = [
        collection.name
        for collection
        in client.list_collections()
    ]

    logger.info(
        f"Available collections: "
        f"{available_collections}"
    )

    if COLLECTION_NAME not in available_collections:

        logger.error(
            f"Collection '{COLLECTION_NAME}' "
            f"not found."
        )

        raise RuntimeError(
            "ChromaDB collection missing."
        )

    collection = client.get_collection(
        COLLECTION_NAME
    )

    logger.info(
        f"Connected to collection: "
        f"{COLLECTION_NAME}"
    )

    return client, collection

# =============================================================
# VECTOR NORMALIZATION
# =============================================================

def normalize_vector(
    vector: np.ndarray
):

    denominator = np.linalg.norm(
        vector,
        axis=-1,
        keepdims=True
    )

    denominator[denominator == 0] = 1.0

    return vector / denominator

# =============================================================
# RETRIEVAL PIPELINE
# =============================================================

def retrieve_context(

    query: str,
    text_encoder,
    clip_model,
    clip_tokenizer,
    collection,
    text_k: int = TEXT_TOP_K,
    image_k: int = IMAGE_TOP_K

):

    logger.info(
        f"Running multimodal retrieval "
        f"for query: {query}"
    )

    # =========================================================
    # TEXT RETRIEVAL
    # =========================================================

    text_embedding = text_encoder.encode(
        [query],
        convert_to_numpy=True
    )

    text_results = collection.query(
        query_embeddings=text_embedding.tolist(),
        n_results=text_k,
        where={
            "content_type": "text"
        }
    )

    text_documents = text_results.get(
        "documents",
        [[]]
    )[0]

    text_metadata = text_results.get(
        "metadatas",
        [[]]
    )[0]

    text_distances = text_results.get(
        "distances",
        [[]]
    )[0]

    text_hits = []

    for document, metadata, score in zip(
        text_documents,
        text_metadata,
        text_distances
    ):

        text_hits.append(
            {
                "document": document,
                "metadata": metadata,
                "score": score
            }
        )

    # =========================================================
    # IMAGE RETRIEVAL
    # =========================================================

    with torch.no_grad():

        tokens = clip_tokenizer(
            [query]
        ).to(DEVICE)

        image_embedding = (
            clip_model.encode_text(tokens)
        )

        image_embedding = (
            image_embedding
            / image_embedding.norm(
                dim=-1,
                keepdim=True
            )
        )

        image_embedding = (
            image_embedding
            .cpu()
            .numpy()
        )

    image_results = collection.query(
        query_embeddings=image_embedding.tolist(),
        n_results=image_k,
        where={
            "content_type": "image"
        }
    )

    image_metadata = image_results.get(
        "metadatas",
        [[]]
    )[0]

    image_ids = image_results.get(
        "ids",
        [[]]
    )[0]

    image_distances = image_results.get(
        "distances",
        [[]]
    )[0]

    image_hits = []

    for metadata, item_id, score in zip(
        image_metadata,
        image_ids,
        image_distances
    ):

        image_hits.append(
            {
                "image_path": metadata.get(
                    "image_path"
                ),
                "metadata": metadata,
                "id": item_id,
                "score": score
            }
        )

    logger.info(
        f"Retrieved "
        f"{len(text_hits)} text results and "
        f"{len(image_hits)} image results."
    )

    return text_hits, image_hits

# =============================================================
# INTERACTIVE USER CONTEXT
# =============================================================

def collect_user_context():

    print("\n=================================================")
    print(" Additional Context Collection ")
    print("=================================================\n")

    role = input(
        "User Role (Engineer / Analyst / Architect): "
    ).strip()

    system_type = input(
        "System Type or Domain: "
    ).strip()

    priority = input(
        "Priority Focus (Performance / Security / Scaling): "
    ).strip()

    additional_notes = input(
        "Additional Notes: "
    ).strip()

    return {
        "role": role or "Unknown",
        "system_type": system_type or "Unknown",
        "priority": priority or "Unknown",
        "additional_notes": additional_notes or "None"
    }

# =============================================================
# BUILD PROMPT
# =============================================================

def build_multimodal_prompt(

    query: str,
    user_context: dict,
    text_hits: List[dict],
    image_hits: List[dict]

):

    system_prompt = (
        "You are an enterprise AI assistant specialized "
        "in multimodal retrieval and reasoning.\n"
        "Use only the retrieved context to answer.\n"
        "Do not hallucinate or invent references.\n"
    )

    # =========================================================
    # USER CONTEXT
    # =========================================================

    context_lines = [
        "User Context:"
    ]

    for key, value in user_context.items():

        context_lines.append(
            f"- {key}: {value}"
        )

    context_block = "\n".join(
        context_lines
    )

    # =========================================================
    # TEXT SNIPPETS
    # =========================================================

    snippet_lines = []

    for index, item in enumerate(
        text_hits,
        start=1
    ):

        document = (
            item.get("document", "")
            .replace("\n", " ")
        )

        metadata = item.get(
            "metadata",
            {}
        )

        source = metadata.get(
            "source_file",
            "unknown"
        )

        section = metadata.get(
            "section_title",
            "unknown"
        )

        short_document = document[:400]

        snippet_lines.append(
            f"[{index}] "
            f"({source} | {section}) "
            f"{short_document}..."
        )

    snippets_block = (
        "Retrieved Documents:\n"
        + "\n".join(snippet_lines)
    )

    # =========================================================
    # IMAGE REFERENCES
    # =========================================================

    image_lines = []

    for index, item in enumerate(
        image_hits,
        start=1
    ):

        metadata = item.get(
            "metadata",
            {}
        )

        image_lines.append(
            f"[{index}] "
            f"{item.get('image_path')} "
            f"({metadata.get('source_file')})"
        )

    image_block = (
        "Retrieved Images:\n"
        + "\n".join(image_lines)
    )

    # =========================================================
    # TASK INSTRUCTION
    # =========================================================

    instruction = (
        "\nTask:\n"
        "Provide a concise, technically grounded answer.\n"
        "Use retrieved evidence wherever applicable.\n"
        "Include:\n"
        "- Summary\n"
        "- Key Findings\n"
        "- Technical Reasoning\n"
        "- Recommendations\n"
    )

    prompt = (
        system_prompt
        + "\n"
        + f"User Query: {query}\n\n"
        + context_block
        + "\n\n"
        + snippets_block
        + "\n\n"
        + image_block
        + "\n"
        + instruction
    )

    return prompt

# =============================================================
# GENERATE RESPONSE
# =============================================================

def generate_response(

    processor,
    model,
    prompt_text: str,
    images: Optional[List[Image.Image]] = None

):

    if images:

        images = images[:2]

        current_tokens = (
            prompt_text.count("<image>")
        )

        if current_tokens < len(images):

            prompt_text = (
                ("<image>\n" * (
                    len(images) - current_tokens
                ))
                + prompt_text
            )

    inputs = processor(
        text=prompt_text,
        images=images if images else None,
        return_tensors="pt"
    )

    inputs = {
        key: (
            value.to(DEVICE)
            if isinstance(value, torch.Tensor)
            else value
        )
        for key, value in inputs.items()
    }

    logger.info(
        "Generating multimodal response..."
    )

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS
        )

    decoded_output = processor.batch_decode(
        outputs,
        skip_special_tokens=True
    )[0]

    return decoded_output

# =============================================================
# MAIN PIPELINE
# =============================================================

def main():

    # =========================================================
    # LOAD MODELS
    # =========================================================

    (
        processor,
        multimodal_model,
        local_loaded
    ) = load_multimodal_model(
        LOCAL_MODEL_PATH
    )

    (
        text_encoder,
        clip_model,
        clip_tokenizer,
        clip_preprocess
    ) = load_retrieval_engine()

    # =========================================================
    # DATABASE
    # =========================================================

    (
        client,
        collection
    ) = connect_vector_database()

    # =========================================================
    # USER QUERY
    # =========================================================

    print("\n=================================================")
    print(" SkyLens AI - Multimodal Assistant ")
    print("=================================================\n")

    user_query = input(
        "Enter your query: "
    ).strip()

    if not user_query:

        logger.error(
            "No query provided."
        )

        return

    # =========================================================
    # USER CONTEXT
    # =========================================================

    user_context = collect_user_context()

    # =========================================================
    # OPTIONAL IMAGE INPUT
    # =========================================================

    image_path = input(
        "\nOptional image path "
        "(press Enter to skip): "
    ).strip() or None

    user_images = []

    if image_path:

        if os.path.exists(image_path):

            try:

                image = Image.open(
                    image_path
                ).convert("RGB")

                user_images.append(image)

                logger.info(
                    f"Loaded image: {image_path}"
                )

            except Exception as error:

                logger.warning(
                    f"Failed to open image.\n"
                    f"Reason: {error}"
                )

        else:

            logger.warning(
                f"Image path does not exist: "
                f"{image_path}"
            )

    # =========================================================
    # RETRIEVAL
    # =========================================================

    (
        text_hits,
        image_hits
    ) = retrieve_context(
        user_query,
        text_encoder,
        clip_model,
        clip_tokenizer,
        collection
    )

    # =========================================================
    # DISPLAY RETRIEVED RESULTS
    # =========================================================

    print("\n=================================================")
    print(" Retrieved Text Results ")
    print("=================================================\n")

    for index, item in enumerate(
        text_hits,
        start=1
    ):

        metadata = item.get(
            "metadata",
            {}
        )

        print(
            f"[{index}] "
            f"{metadata.get('source_file')} "
            f"| Section: "
            f"{metadata.get('section_title')}"
        )

        print(
            f"Score: {item.get('score')}"
        )

        print(
            f"{item.get('document')[:200]}...\n"
        )

    print("\n=================================================")
    print(" Retrieved Image Results ")
    print("=================================================\n")

    for index, item in enumerate(
        image_hits,
        start=1
    ):

        metadata = item.get(
            "metadata",
            {}
        )

        print(
            f"[{index}] "
            f"{item.get('image_path')}"
        )

        print(
            f"Source: "
            f"{metadata.get('source_file')}"
        )

        print(
            f"Score : "
            f"{item.get('score')}\n"
        )

    # =========================================================
    # BUILD PROMPT
    # =========================================================

    prompt = build_multimodal_prompt(
        user_query,
        user_context,
        text_hits,
        image_hits
    )

    # =========================================================
    # PREPARE IMAGES
    # =========================================================

    images_to_send = []

    if user_images:

        images_to_send.extend(
            user_images
        )

    for item in image_hits[:1]:

        retrieved_image_path = item.get(
            "image_path"
        )

        if (
            retrieved_image_path
            and os.path.exists(
                retrieved_image_path
            )
        ):

            try:

                images_to_send.append(
                    Image.open(
                        retrieved_image_path
                    ).convert("RGB")
                )

            except Exception as error:

                logger.warning(
                    f"Failed to load "
                    f"retrieved image.\n"
                    f"Reason: {error}"
                )

    # =========================================================
    # GENERATE RESPONSE
    # =========================================================

    answer = generate_response(
        processor,
        multimodal_model,
        prompt,
        images=images_to_send
        if images_to_send
        else None
    )

    # =========================================================
    # FINAL OUTPUT
    # =========================================================

    print("\n=================================================")
    print(" SkyLens AI - Final Response ")
    print("=================================================\n")

    print(answer)

    print("\n=================================================")
    print(" Retrieved Image Paths ")
    print("=================================================\n")

    for item in image_hits:

        print(
            f"- {item.get('image_path')}"
        )

# =============================================================
# ENTRY POINT
# =============================================================

if __name__ == "__main__":

    start_time = time.time()

    try:

        main()

    except Exception as error:

        logger.exception(
            f"Unhandled pipeline error: {error}"
        )

    finally:

        logger.info(
            f"Total Runtime: "
            f"{time.time() - start_time:.1f}s"
        )
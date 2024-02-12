#!/usr/bin/env python3

# =============================================================
# SkyLens AI - Multimodal Retrieval Pipeline v3
# =============================================================
#
# Enterprise Multimodal AI Assistant
#
# Features:
#
# • IDEFICS2 Vision-Language Inference
# • ChromaDB Hybrid Retrieval
# • OpenCLIP Visual Search
# • MiniLM Semantic Retrieval
# • Persistent Session Memory
# • Interactive Clarification Workflow
# • Robust Vector Validation
# • CPU-Safe Retrieval Engine
#
# =============================================================

import os
import sys
import time
import json
import uuid
import torch
import chromadb
import open_clip
import numpy as np

from PIL import Image
from loguru import logger

from typing import (
    List,
    Optional,
    Tuple,
    Dict
)

from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText
)

from sentence_transformers import (
    SentenceTransformer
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

LOCAL_IDEFICS_SNAPSHOT = (
    "/teamspace/studios/this_studio/.cache/huggingface/hub/"
    "models--HuggingFaceM4--idefics2-8b/snapshots/"
    "2c42686c57fe21cf0348c9ce1077d094b72e7698"
)

# =============================================================
# DATABASE CONFIGURATION
# =============================================================

CHROMA_DB_PATH = "../output_db"

TEXT_COLLECTION = (
    "enterprise_text_collection"
)

IMAGE_COLLECTION = (
    "enterprise_image_collection"
)

# =============================================================
# PIPELINE PARAMETERS
# =============================================================

TEXT_TOP_K = 6
IMAGE_TOP_K = 6

MAX_NEW_TOKENS = 512
MAX_CLARIFICATION_ROUNDS = 3

# =============================================================
# SESSION STORAGE
# =============================================================

SESSIONS_DIR = "./sessions"

os.makedirs(
    SESSIONS_DIR,
    exist_ok=True
)

# =============================================================
# VALIDATE MODEL SNAPSHOT
# =============================================================

def validate_snapshot(

    snapshot_path: str

) -> Tuple[bool, List[str]]:

    if not os.path.isdir(snapshot_path):

        return False, [
            f"Snapshot path not found: "
            f"{snapshot_path}"
        ]

    files = os.listdir(snapshot_path)

    model_shards = [

        file
        for file in files

        if (
            file.startswith("model-")
            and file.endswith(".safetensors")
        )
    ]

    if len(model_shards) == 0:

        return False, [
            "No safetensor model shards found."
        ]

    return True, model_shards

# =============================================================
# SESSION MANAGEMENT
# =============================================================

def save_session(

    session_id: str,
    session_data: dict

):

    session_path = os.path.join(
        SESSIONS_DIR,
        f"{session_id}.json"
    )

    with open(
        session_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            session_data,
            file,
            indent=2,
            ensure_ascii=False
        )

def load_session(

    session_id: str

):

    session_path = os.path.join(
        SESSIONS_DIR,
        f"{session_id}.json"
    )

    if os.path.exists(session_path):

        with open(
            session_path,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    return {
        "session_id": session_id,
        "history": [],
        "user_context": {}
    }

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
# LOAD IDEFICS2
# =============================================================

def load_idefics(

    snapshot_path: str

):

    snapshot_valid, details = (
        validate_snapshot(snapshot_path)
    )

    # =========================================================
    # LOCAL MODEL
    # =========================================================

    if snapshot_valid:

        logger.info(
            "Loading IDEFICS2 from local snapshot."
        )

        processor = (
            AutoProcessor.from_pretrained(
                snapshot_path,
                local_files_only=True
            )
        )

        model = (
            AutoModelForImageTextToText
            .from_pretrained(
                snapshot_path,
                local_files_only=True,
                torch_dtype=torch.float16,
                device_map="auto"
            )
        )

        return processor, model, True

    # =========================================================
    # REMOTE FALLBACK
    # =========================================================

    logger.warning(
        f"Local snapshot validation failed.\n"
        f"Reason: {details}"
    )

    logger.warning(
        "Attempting remote HuggingFace load."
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

    return processor, model, False

# =============================================================
# LOAD RETRIEVAL MODELS
# =============================================================

def load_retrieval():

    logger.info(
        "Loading retrieval encoders on CPU..."
    )

    retrieval_device = torch.device(
        "cpu"
    )

    # =========================================================
    # TEXT ENCODER
    # =========================================================

    text_encoder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device=str(retrieval_device)
    )

    # =========================================================
    # OPENCLIP
    # =========================================================

    (
        clip_model,
        clip_preprocess_train,
        clip_preprocess_validation
    ) = open_clip.create_model_and_transforms(
        "ViT-B-32",
        pretrained="openai"
    )

    clip_tokenizer = (
        open_clip.get_tokenizer(
            "ViT-B-32"
        )
    )

    try:

        clip_model = (
            clip_model
            .to(retrieval_device)
            .eval()
        )

    except Exception as error:

        logger.warning(
            f"Could not move CLIP model "
            f"to CPU.\nReason: {error}"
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
# CHROMADB CONNECTION
# =============================================================

def ensure_collections(

    client

):

    collection_names = [

        collection.name
        for collection
        in client.list_collections()
    ]

    if (
        TEXT_COLLECTION not in collection_names
        or IMAGE_COLLECTION not in collection_names
    ):

        raise RuntimeError(
            f"Required Chroma collections missing.\n"
            f"Available: {collection_names}"
        )

def connect_chroma(

    db_path=CHROMA_DB_PATH

):

    absolute_db_path = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            db_path
        )
    )

    logger.info(
        f"Connecting to ChromaDB: "
        f"{absolute_db_path}"
    )

    # =========================================================
    # LEGACY PERSISTENT CLIENT
    # =========================================================

    try:

        client = chromadb.PersistentClient(
            path=absolute_db_path
        )

        ensure_collections(client)

        text_collection = (
            client.get_collection(
                TEXT_COLLECTION
            )
        )

        image_collection = (
            client.get_collection(
                IMAGE_COLLECTION
            )
        )

        logger.info(
            "Connected using PersistentClient."
        )

        return (
            client,
            text_collection,
            image_collection
        )

    except Exception as persistent_error:

        logger.warning(
            f"PersistentClient failed.\n"
            f"Reason: {persistent_error}"
        )

    # =========================================================
    # FALLBACK CLIENT API
    # =========================================================

    try:

        from chromadb.config import Settings

        client = chromadb.Client(
            Settings(
                chroma_db_impl="sqlite",
                persist_directory=absolute_db_path,
                anonymized_telemetry=False
            )
        )

        ensure_collections(client)

        text_collection = (
            client.get_collection(
                TEXT_COLLECTION
            )
        )

        image_collection = (
            client.get_collection(
                IMAGE_COLLECTION
            )
        )

        logger.info(
            "Connected using fallback client API."
        )

        return (
            client,
            text_collection,
            image_collection
        )

    except Exception as fallback_error:

        logger.error(
            f"Failed to connect to ChromaDB.\n"
            f"Reason: {fallback_error}"
        )

        raise RuntimeError(
            "ChromaDB connection failed."
        )

# =============================================================
# EMBEDDING CONVERSION
# =============================================================

def convert_embeddings_to_list(

    embedding_array

):

    if isinstance(
        embedding_array,
        torch.Tensor
    ):

        embedding_array = (
            embedding_array
            .detach()
            .cpu()
            .numpy()
        )

    embedding_array = np.asarray(
        embedding_array
    )

    while embedding_array.ndim > 2:

        embedding_array = np.squeeze(
            embedding_array,
            axis=0
        )

    if embedding_array.ndim == 1:

        embedding_array = np.expand_dims(
            embedding_array,
            axis=0
        )

    embedding_array = (
        embedding_array
        .astype(np.float32)
    )

    return embedding_array.tolist()

# =============================================================
# RETRIEVAL PIPELINE
# =============================================================

def retrieve(

    query: str,
    text_encoder,
    clip_model,
    clip_tokenizer,
    text_collection,
    image_collection,
    text_k=TEXT_TOP_K,
    image_k=IMAGE_TOP_K

):

    logger.info(
        f"Starting retrieval for query: "
        f"{query}"
    )

    text_hits = []
    image_hits = []

    # =========================================================
    # TEXT RETRIEVAL
    # =========================================================

    try:

        text_embedding = text_encoder.encode(
            [query],
            convert_to_numpy=True
        )

        text_embedding = np.asarray(
            text_embedding
        )

        if text_embedding.ndim == 1:

            text_embedding = np.expand_dims(
                text_embedding,
                axis=0
            )

        logger.info(
            f"Text embedding shape: "
            f"{text_embedding.shape}"
        )

        text_embedding_list = (
            convert_embeddings_to_list(
                text_embedding
            )
        )

        text_results = text_collection.query(
            query_embeddings=text_embedding_list,
            n_results=text_k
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

        for index, document in enumerate(
            documents
        ):

            text_hits.append(
                {
                    "document": document,
                    "metadata": metadatas[index],
                    "score": distances[index]
                }
            )

        logger.info(
            f"Retrieved "
            f"{len(text_hits)} text documents."
        )

    except Exception as error:

        logger.warning(
            f"Text retrieval failed.\n"
            f"Reason: {error}"
        )

    # =========================================================
    # IMAGE RETRIEVAL
    # =========================================================

    try:

        model_device = next(
            clip_model.parameters()
        ).device

        tokens = clip_tokenizer(
            [query]
        )

        if isinstance(tokens, torch.Tensor):

            tokens = tokens.to(model_device)

        with torch.no_grad():

            clip_embedding = (
                clip_model.encode_text(tokens)
            )

            clip_embedding = (
                clip_embedding
                / clip_embedding.norm(
                    dim=-1,
                    keepdim=True
                )
            )

        logger.info(
            f"CLIP embedding shape: "
            f"{tuple(clip_embedding.shape)}"
        )

        clip_embedding_list = (
            convert_embeddings_to_list(
                clip_embedding
            )
        )

        image_results = image_collection.query(
            query_embeddings=clip_embedding_list,
            n_results=image_k
        )

        image_ids = image_results.get(
            "ids",
            [[]]
        )[0]

        image_metadatas = image_results.get(
            "metadatas",
            [[]]
        )[0]

        image_distances = image_results.get(
            "distances",
            [[]]
        )[0]

        for index, image_id in enumerate(
            image_ids
        ):

            metadata = image_metadatas[index]

            image_path = (
                metadata.get("image_path")
                or metadata.get("path")
                or metadata.get("uri")
            )

            if (
                image_path
                and not os.path.isabs(
                    image_path
                )
            ):

                candidate_path = os.path.abspath(
                    os.path.join(
                        os.path.dirname(__file__),
                        "..",
                        image_path
                    )
                )

                if os.path.exists(candidate_path):

                    image_path = candidate_path

            image_hits.append(
                {
                    "id": image_id,
                    "image_path": image_path,
                    "metadata": metadata,
                    "score": image_distances[index]
                }
            )

        logger.info(
            f"Retrieved "
            f"{len(image_hits)} images."
        )

    except Exception as error:

        logger.warning(
            f"Image retrieval failed.\n"
            f"Reason: {error}"
        )

    logger.info(
        f"Retrieval complete.\n"
        f"Text Results: {len(text_hits)} | "
        f"Image Results: {len(image_hits)}"
    )

    return text_hits, image_hits

# =============================================================
# SYSTEM PROMPT
# =============================================================

SYSTEM_PROMPT = """
You are an enterprise multimodal AI assistant.

Rules:

- Use only retrieved evidence.
- Avoid hallucinations.
- Ask clarification questions if critical information is missing.
- Return valid JSON only.

Output format:

{
  "clarify": ["question 1", "question 2"]
}

OR

{
  "final_answer": "structured technical answer"
}
"""

# =============================================================
# BUILD PROMPT
# =============================================================

def build_prompt(

    user_query,
    user_context,
    text_hits,
    image_hits

):

    text_context = "\n".join(

        [
            f"[{index + 1}] "
            f"{item['document']}"

            for index, item
            in enumerate(text_hits)
        ]
    )

    image_context = "\n".join(

        [
            f"Image {index + 1}: "
            f"{item.get('image_path')}"

            for index, item
            in enumerate(image_hits)
        ]
    )

    prompt = f"""
{SYSTEM_PROMPT}

User Context:
{json.dumps(user_context, indent=2)}

User Query:
{user_query}

Retrieved Text Evidence:
{text_context}

Retrieved Visual Evidence:
{image_context}

Instructions:
- Provide technically grounded reasoning
- Use retrieved evidence only
- Include:
  • Summary
  • Key Findings
  • Technical Analysis
  • Recommendations
  • References
"""

    return prompt

# =============================================================
# GENERATE RESPONSE
# =============================================================

def generate_with_idefics(

    processor,
    model,
    prompt_text: str,
    images: Optional[List[Image.Image]] = None

):

    images = images or []

    if images:

        required_tokens = len(images)

        current_tokens = (
            prompt_text.count("<image>")
        )

        if current_tokens < required_tokens:

            prompt_text = (
                ("<image>\n" * (
                    required_tokens
                    - current_tokens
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

        for key, value
        in inputs.items()
    }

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

    logger.info(
        f"Runtime Device: {DEVICE}"
    )

    # =========================================================
    # LOAD MODELS
    # =========================================================

    (
        processor,
        idefics_model,
        local_loaded
    ) = load_idefics(
        LOCAL_IDEFICS_SNAPSHOT
    )

    (
        text_encoder,
        clip_model,
        clip_tokenizer,
        clip_transforms
    ) = load_retrieval()

    (
        client,
        text_collection,
        image_collection
    ) = connect_chroma()

    # =========================================================
    # SESSION
    # =========================================================

    session_id = input(
        "Session ID "
        "(press Enter for new session): "
    ).strip() or str(uuid.uuid4())[:8]

    session = load_session(
        session_id
    )

    logger.info(
        f"Session Started: {session_id}"
    )

    # =========================================================
    # MAIN LOOP
    # =========================================================

    while True:

        user_query = input(
            "\nEnter your query "
            "(or type 'exit'): "
        ).strip()

        if not user_query:

            print(
                "Please enter a valid query."
            )

            continue

        if user_query.lower() in (
            "exit",
            "quit"
        ):

            save_session(
                session_id,
                session
            )

            logger.info(
                f"Session saved: {session_id}"
            )

            break

        # =====================================================
        # CURRENT MEMORY
        # =====================================================

        print("\nCurrent Session Context:\n")

        for key, value in (
            session.get(
                "user_context",
                {}
            ).items()
        ):

            print(f"- {key}: {value}")

        # =====================================================
        # RETRIEVAL
        # =====================================================

        (
            text_hits,
            image_hits
        ) = retrieve(
            user_query,
            text_encoder,
            clip_model,
            clip_tokenizer,
            text_collection,
            image_collection
        )

        session["history"].append(
            {
                "role": "user",
                "query": user_query,
                "timestamp": time.time()
            }
        )

        # =====================================================
        # OPTIONAL IMAGE INPUT
        # =====================================================

        image_path = input(
            "\nOptional image path "
            "(press Enter to skip): "
        ).strip() or None

        user_images = []

        if image_path:

            if os.path.exists(image_path):

                try:

                    user_images.append(
                        Image.open(
                            image_path
                        ).convert("RGB")
                    )

                except Exception as error:

                    logger.warning(
                        f"Failed to open image.\n"
                        f"Reason: {error}"
                    )

        # =====================================================
        # PROMPT
        # =====================================================

        user_context = session.get(
            "user_context",
            {}
        )

        prompt = build_prompt(
            user_query,
            user_context,
            text_hits,
            image_hits
        )

        clarification_round = 0

        # =====================================================
        # ITERATIVE CLARIFICATION LOOP
        # =====================================================

        while clarification_round < MAX_CLARIFICATION_ROUNDS:

            clarification_round += 1

            logger.info(
                f"Generation Round: "
                f"{clarification_round}"
            )

            images_to_send = (
                user_images[:1]
            )

            # =================================================
            # RETRIEVED IMAGE
            # =================================================

            if image_hits:

                top_image_path = (
                    image_hits[0].get(
                        "image_path"
                    )
                )

                if (
                    top_image_path
                    and os.path.exists(
                        top_image_path
                    )
                ):

                    try:

                        images_to_send.append(
                            Image.open(
                                top_image_path
                            ).convert("RGB")
                        )

                    except Exception as error:

                        logger.warning(
                            f"Could not load "
                            f"retrieved image.\n"
                            f"Reason: {error}"
                        )

            # =================================================
            # GENERATE OUTPUT
            # =================================================

            raw_output = generate_with_idefics(
                processor,
                idefics_model,
                prompt,
                images=images_to_send
                if images_to_send
                else None
            )

            parsed_output = None

            try:

                parsed_output = json.loads(
                    raw_output.strip()
                )

            except Exception:

                try:

                    json_start = raw_output.find("{")

                    parsed_output = json.loads(
                        raw_output[json_start:]
                    )

                except Exception:

                    logger.warning(
                        "Model did not return valid JSON."
                    )

                    parsed_output = {
                        "final_answer": raw_output
                    }

            # =================================================
            # CLARIFICATION QUESTIONS
            # =================================================

            if (
                "clarify" in parsed_output
                and isinstance(
                    parsed_output["clarify"],
                    list
                )
                and len(
                    parsed_output["clarify"]
                ) > 0
            ):

                clarification_answers = {}

                print(
                    "\nAdditional clarification required:\n"
                )

                for question in (
                    parsed_output["clarify"]
                ):

                    answer = input(
                        f"{question} "
                    ).strip()

                    clarification_answers[
                        question
                    ] = answer or None

                for question, answer in (
                    clarification_answers.items()
                ):

                    context_key = (
                        question
                        .lower()
                        .replace(" ", "_")[:60]
                    )

                    session.setdefault(
                        "user_context",
                        {}
                    )

                    session["user_context"][
                        context_key
                    ] = answer

                save_session(
                    session_id,
                    session
                )

                user_context = session.get(
                    "user_context",
                    {}
                )

                prompt = build_prompt(
                    user_query,
                    user_context,
                    text_hits,
                    image_hits
                )

                continue

            # =================================================
            # FINAL RESPONSE
            # =================================================

            final_answer = (
                parsed_output.get(
                    "final_answer",
                    raw_output
                )
            )

            session["history"].append(
                {
                    "role": "assistant",
                    "response": final_answer,
                    "timestamp": time.time()
                }
            )

            save_session(
                session_id,
                session
            )

            # =================================================
            # AUDIT RESULTS
            # =================================================

            print(
                "\n================================================="
            )

            print(
                " Retrieved Image Audit "
            )

            print(
                "=================================================\n"
            )

            for item in image_hits:

                print(
                    f"- {item.get('image_path')}"
                )

            # =================================================
            # FINAL OUTPUT
            # =================================================

            print(
                "\n================================================="
            )

            print(
                " SkyLens AI - Final Response "
            )

            print(
                "=================================================\n"
            )

            print(final_answer)

            print(
                "\n=================================================\n"
            )

            break

# =============================================================
# ENTRY POINT
# =============================================================

if __name__ == "__main__":

    start_time = time.time()

    try:

        main()

    except Exception as error:

        logger.exception(
            f"Fatal pipeline error: {error}"
        )

    finally:

        logger.info(
            f"Execution completed in "
            f"{time.time() - start_time:.1f}s"
        )
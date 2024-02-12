#!/usr/bin/env python3

# =============================================================
# SkyLens AI - Advanced Multimodal Reasoning Pipeline
# =============================================================
#
# Enterprise-Grade Multimodal AI Assistant
#
# Features:
#
# • IDEFICS2 Multimodal Reasoning
# • Persistent Session Memory
# • Hybrid Text + Image Retrieval
# • Interactive Clarification Workflow
# • ChromaDB Semantic Search
# • OpenCLIP Visual Retrieval
# • Structured AI Responses
# • Retrieval Auditing & Traceability
# • Local + Remote Image Support
#
# =============================================================

import os
import re
import sys
import json
import uuid
import time
import torch
import chromadb
import open_clip
import tempfile
import urllib.request
import numpy as np

from PIL import Image
from loguru import logger

from statistics import mean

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
# PIPELINE SETTINGS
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
# SNAPSHOT VALIDATION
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
# IMAGE FETCHER
# =============================================================

def fetch_image(

    path_or_url: Optional[str]

):

    if not path_or_url:

        return None

    try:

        # =====================================================
        # LOCAL FILE
        # =====================================================

        if os.path.exists(path_or_url):

            return (
                Image.open(path_or_url)
                .convert("RGB")
            )

        # =====================================================
        # REMOTE URL
        # =====================================================

        if (
            path_or_url.startswith("http://")
            or path_or_url.startswith("https://")
        ):

            temp_fd, temp_path = (
                tempfile.mkstemp(
                    suffix=".jpg"
                )
            )

            os.close(temp_fd)

            urllib.request.urlretrieve(
                path_or_url,
                temp_path
            )

            image = (
                Image.open(temp_path)
                .convert("RGB")
            )

            try:

                os.remove(temp_path)

            except Exception:
                pass

            return image

        return None

    except Exception as error:

        logger.warning(
            f"Failed to fetch image.\n"
            f"Reason: {error}"
        )

        return None

# =============================================================
# LOAD IDEFICS2
# =============================================================

def load_idefics_model(

    snapshot_path: str

):

    snapshot_valid, details = (
        validate_snapshot(snapshot_path)
    )

    if not snapshot_valid:

        logger.warning(
            f"Local snapshot validation failed.\n"
            f"Reason: {details}"
        )

        logger.warning(
            "Attempting remote model loading."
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

# =============================================================
# LOAD RETRIEVAL MODELS
# =============================================================

def load_retrieval_models():

    logger.info(
        "Loading retrieval encoders..."
    )

    text_encoder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device=DEVICE
    )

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

    clip_model = (
        clip_model
        .to(DEVICE)
        .eval()
    )

    logger.info(
        "Retrieval encoders loaded."
    )

    return (
        text_encoder,
        clip_model,
        clip_tokenizer,
        clip_preprocess_train
    )

# =============================================================
# CONNECT CHROMADB
# =============================================================

def connect_vector_database(

    db_path=CHROMA_DB_PATH

):

    logger.info(
        f"Connecting to ChromaDB: "
        f"{db_path}"
    )

    client = chromadb.PersistentClient(
        path=db_path
    )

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
            f"Missing required collections.\n"
            f"Available: {collection_names}"
        )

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

    return (
        client,
        text_collection,
        image_collection
    )

# =============================================================
# MULTIMODAL RETRIEVAL
# =============================================================

def retrieve_context(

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
        f"Retrieving context for query: "
        f"{query}"
    )

    # =========================================================
    # TEXT SEARCH
    # =========================================================

    text_embedding = text_encoder.encode(
        [query],
        convert_to_numpy=True
    )

    text_results = text_collection.query(
        query_embeddings=text_embedding.tolist(),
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

    text_hits = []

    for index in range(len(documents)):

        text_hits.append(
            {
                "document": documents[index],
                "metadata": metadatas[index],
                "score": distances[index]
            }
        )

    # =========================================================
    # IMAGE SEARCH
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

        image_embedding_np = (
            image_embedding
            .cpu()
            .numpy()
        )

    image_results = image_collection.query(
        query_embeddings=image_embedding_np.tolist(),
        n_results=image_k
    )

    image_metadatas = image_results.get(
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

    for index, image_id in enumerate(
        image_ids
    ):

        metadata = image_metadatas[index]

        image_path = (
            metadata.get("image_path")
            or metadata.get("path")
            or metadata.get("image")
            or metadata.get("url")
        )

        image_hits.append(
            {
                "id": image_id,
                "image_path": image_path,
                "metadata": metadata,
                "score": image_distances[index]
            }
        )

    # =========================================================
    # SORT RESULTS
    # =========================================================

    scores = [
        item["score"]
        for item in image_hits
        if item.get("score") is not None
    ]

    average_score = (
        mean(scores)
        if len(scores) > 0
        else None
    )

    if average_score is not None:

        if average_score > 1.0:

            image_hits = sorted(
                image_hits,
                key=lambda item: item.get(
                    "score",
                    float("inf")
                )
            )

        else:

            image_hits = sorted(
                image_hits,
                key=lambda item: -item.get(
                    "score",
                    0
                )
            )

    image_hits = image_hits[:image_k]

    logger.info(
        f"Retrieved "
        f"{len(text_hits)} text items and "
        f"{len(image_hits)} image items."
    )

    return text_hits, image_hits

# =============================================================
# SYSTEM PROMPT
# =============================================================

SYSTEM_PROMPT = """
You are an enterprise multimodal AI assistant.

Your responsibilities:

- Analyze both text and visual evidence
- Use only retrieved context
- Avoid hallucinations
- Ask clarification questions if critical context is missing
- Provide concise technical reasoning
- Cite retrieved evidence when relevant

Response format:

{
  "clarify": ["question 1", "question 2"]
}

OR

{
  "final_answer": "structured answer"
}

Always return valid JSON.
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

    # =========================================================
    # USER CONTEXT
    # =========================================================

    context_block = "\n".join(
        [
            f"- {key}: {value}"
            for key, value
            in user_context.items()
        ]
    )

    # =========================================================
    # TEXT SNIPPETS
    # =========================================================

    text_context = "\n".join(

        [
            f"[{index + 1}] "
            f"{item['document'][:400]}"

            for index, item
            in enumerate(text_hits)
        ]
    )

    # =========================================================
    # IMAGE REFERENCES
    # =========================================================

    image_context = "\n".join(

        [
            f"[{index + 1}] "
            f"{item.get('image_path')}"

            for index, item
            in enumerate(image_hits)
        ]
    )

    # =========================================================
    # FINAL PROMPT
    # =========================================================

    prompt = f"""
{SYSTEM_PROMPT}

User Context:
{context_block}

User Query:
{user_query}

Retrieved Text Evidence:
{text_context}

Retrieved Visual Evidence:
{image_context}

Instructions:
- Analyze both text and image evidence
- Provide technically accurate reasoning
- Include:
  • Summary
  • Key Findings
  • Technical Analysis
  • Recommendations
  • References
"""

    return prompt

# =============================================================
# JSON EXTRACTION
# =============================================================

def extract_json(

    raw_text: str

):

    try:

        match = re.search(
            r"\{.*\}",
            raw_text,
            re.DOTALL
        )

        if match:

            return json.loads(
                match.group(0)
            )

    except Exception:

        return None

    return None

# =============================================================
# GENERATE RESPONSE
# =============================================================

def generate_response(

    processor,
    model,
    prompt_text,
    images=None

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
# MAIN INTERACTIVE PIPELINE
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
    ) = load_idefics_model(
        LOCAL_IDEFICS_SNAPSHOT
    )

    (
        text_encoder,
        clip_model,
        clip_tokenizer,
        clip_preprocess
    ) = load_retrieval_models()

    # =========================================================
    # DATABASE
    # =========================================================

    (
        client,
        text_collection,
        image_collection
    ) = connect_vector_database()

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
        f"Session Loaded: {session_id}"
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
        ) = retrieve_context(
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
        # BUILD PROMPT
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

        rounds = 0

        # =====================================================
        # ITERATIVE CLARIFICATION LOOP
        # =====================================================

        while rounds < MAX_CLARIFICATION_ROUNDS:

            rounds += 1

            logger.info(
                f"Generation Round: {rounds}"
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

                fetched_image = fetch_image(
                    top_image_path
                )

                if fetched_image:

                    images_to_send.append(
                        fetched_image
                    )

            # =================================================
            # GENERATION
            # =================================================

            raw_output = generate_response(
                processor,
                idefics_model,
                prompt,
                images=images_to_send
                if images_to_send
                else None
            )

            parsed_output = extract_json(
                raw_output.strip()
            )

            if not parsed_output:

                logger.warning(
                    "JSON parsing failed."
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
            # AUDIT LOG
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

                print(
                    f"Metadata Keys: "
                    f"{list(item.get('metadata', {}).keys())}\n"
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
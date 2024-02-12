#!/usr/bin/env python3

# =============================================================
# SkyLens AI - Stable Multimodal Pipeline v3 Fix
# =============================================================
#
# Production-Ready Enterprise Multimodal Assistant
#
# Features:
#
# • Stable IDEFICS2 Integration
# • Confidence-Aware Retrieval
# • ChromaDB Hybrid Search
# • OpenCLIP Visual Embeddings
# • Semantic Text Retrieval
# • Dynamic Clarification Questions
# • Retrieval Confidence Scoring
# • Structured Clinical/Technical Responses
# • Image Token Synchronization Fix
# • Safe JSON Parsing
#
# =============================================================

import os
import sys
import json
import torch
import logging
import chromadb
import open_clip
import numpy as np

from PIL import Image

from sentence_transformers import (
    SentenceTransformer
)

from transformers import (
    AutoProcessor
)

try:

    from transformers import (
        AutoModelForImageTextToText
        as AutoModelForVision2Seq
    )

except ImportError:

    from transformers import (
        AutoModelForVision2Seq
    )

# =============================================================
# LOGGING CONFIGURATION
# =============================================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s - "
        "%(levelname)s - "
        "%(message)s"
    )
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
# CHROMADB COLLECTIONS
# =============================================================

TEXT_COLLECTION_NAME = (
    "enterprise_text_collection"
)

IMAGE_COLLECTION_NAME = (
    "enterprise_image_collection"
)

# =============================================================
# RETRIEVAL THRESHOLDS
# =============================================================

HIGH_CONFIDENCE_THRESHOLD = 0.75
LOW_CONFIDENCE_THRESHOLD = 0.45

# =============================================================
# RETRIEVAL LIMITS
# =============================================================

MAX_IMAGES_TO_SEND = 2

TOP_K_TEXT = 5
TOP_K_IMAGE = 5

# =============================================================
# LOAD RETRIEVAL MODELS
# =============================================================

def load_retrieval_encoders():

    logging.info(
        "Loading semantic retrieval encoders..."
    )

    # =========================================================
    # TEXT ENCODER
    # =========================================================

    text_encoder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device=DEVICE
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

    clip_model.to(DEVICE)

    clip_tokenizer = (
        open_clip.get_tokenizer(
            "ViT-B-32"
        )
    )

    logging.info(
        "Retrieval models loaded successfully."
    )

    return (
        text_encoder,
        (
            clip_model,
            clip_preprocess_validation,
            clip_tokenizer
        )
    )

# =============================================================
# LOAD IDEFICS2
# =============================================================

def load_idefics(

    model_id=(
        "HuggingFaceM4/idefics2-8b"
    )

):

    logging.info(
        "Loading IDEFICS2 model..."
    )

    processor = (
        AutoProcessor.from_pretrained(
            model_id,
            local_files_only=True
        )
    )

    # =========================================================
    # REMOVE CHAT TEMPLATE
    # =========================================================

    try:

        if (
            hasattr(processor, "config")
            and isinstance(
                processor.config,
                dict
            )
        ):

            processor.config.pop(
                "chat_template",
                None
            )

    except Exception:
        pass

    model = (
        AutoModelForVision2Seq
        .from_pretrained(
            model_id,
            local_files_only=True,
            device_map="auto",
            torch_dtype=torch.float16
        )
    )

    model.to(DEVICE)

    logging.info(
        "IDEFICS2 model loaded successfully."
    )

    return model, processor

# =============================================================
# CONNECT TO CHROMADB
# =============================================================

def connect_chroma(

    db_path="../output_db"

):

    logging.info(
        "Connecting to ChromaDB..."
    )

    client = chromadb.PersistentClient(
        path=db_path
    )

    collections = {

        collection.name: collection

        for collection
        in client.list_collections()
    }

    text_collection = (

        client.get_collection(
            TEXT_COLLECTION_NAME
        )

        if TEXT_COLLECTION_NAME in collections

        else client.create_collection(
            TEXT_COLLECTION_NAME
        )
    )

    image_collection = (

        client.get_collection(
            IMAGE_COLLECTION_NAME
        )

        if IMAGE_COLLECTION_NAME in collections

        else client.create_collection(
            IMAGE_COLLECTION_NAME
        )
    )

    logging.info(
        f"Available collections: "
        f"{list(collections.keys())}"
    )

    return (
        client,
        text_collection,
        image_collection
    )

# =============================================================
# COMPUTE RETRIEVAL CONFIDENCE
# =============================================================

def compute_confidence(

    retrieval_hits

):

    scores = []

    for hit in retrieval_hits:

        if "score" in hit:

            scores.append(
                float(hit["score"])
            )

        elif "distance" in hit:

            distance = float(
                hit["distance"]
            )

            similarity = (
                1.0 / (1.0 + distance)
            )

            scores.append(similarity)

    if len(scores) == 0:

        return 0.0

    return float(np.mean(scores))

# =============================================================
# BUILD PROMPT
# =============================================================

def build_prompt(

    user_query,
    user_context,
    text_hits,
    image_hits,
    include_images=0

):

    separator_start = (
        "\n--- RETRIEVED CONTEXT ---\n"
    )

    separator_end = (
        "\n--- END CONTEXT ---\n"
    )

    prompt_sections = []

    prompt_sections.append(
        "You are an enterprise multimodal AI assistant."
    )

    prompt_sections.append(
        "Use ONLY retrieved evidence."
    )

    prompt_sections.append(
        "Provide technically accurate reasoning."
    )

    prompt_sections.append(
        "--- BEGIN TASK ---"
    )

    # =========================================================
    # IMAGE TOKENS
    # =========================================================

    if include_images > 0:

        image_tokens = " ".join(

            [
                "<image>"
                for _ in range(include_images)
            ]
        )

        prompt_sections.append(
            f"Images: {image_tokens}"
        )

    # =========================================================
    # USER QUERY
    # =========================================================

    prompt_sections.append(
        f"User Query: {user_query}"
    )

    # =========================================================
    # USER CONTEXT
    # =========================================================

    if user_context:

        prompt_sections.append(
            "\nUser Context:\n"
        )

        prompt_sections.append(
            json.dumps(
                user_context,
                indent=2
            )
        )

    # =========================================================
    # TEXT CONTEXT
    # =========================================================

    prompt_sections.append(
        separator_start
    )

    for index, item in enumerate(
        text_hits[:TOP_K_TEXT]
    ):

        document = (
            item.get("document")
            or item.get("text")
            or ""
        )

        metadata = item.get(
            "metadata",
            {}
        )

        prompt_sections.append(
            f"[Text Source {index + 1}] "
            f"({metadata.get('source_file', 'Unknown')} | "
            f"Page {metadata.get('page_number', 'N/A')}): "
            f"{document}\n"
        )

    # =========================================================
    # IMAGE CONTEXT
    # =========================================================

    for index, item in enumerate(
        image_hits[:TOP_K_IMAGE]
    ):

        metadata = item.get(
            "metadata",
            {}
        )

        image_path = (
            metadata.get("image_path")
            or item.get("image_path")
            or metadata.get("path")
        )

        prompt_sections.append(
            f"[Image Source {index + 1}] "
            f"({metadata.get('source_file', 'Unknown')} | "
            f"Page {metadata.get('page_number', 'N/A')}) "
            f"Path: {image_path}\n"
            f"Description: "
            f"{metadata.get('text_description', '')}\n"
        )

    prompt_sections.append(
        separator_end
    )

    # =========================================================
    # TASK INSTRUCTIONS
    # =========================================================

    prompt_sections.append(
        "Tasks:"
    )

    prompt_sections.append(
        "1) Provide a concise structured answer."
    )

    prompt_sections.append(
        "2) Include Summary, Key Findings, "
        "Technical Analysis, Recommendations, "
        "and References."
    )

    prompt_sections.append(
        "3) If evidence is insufficient, "
        "return JSON with a key named "
        "'clarify' containing 1-2 short "
        "follow-up questions."
    )

    prompt_sections.append(
        "--- END TASK ---"
    )

    return "\n".join(prompt_sections)

# =============================================================
# SAFE JSON PARSER
# =============================================================

def try_parse_json(

    raw_text

):

    try:

        json_start = raw_text.find("{")

        if json_start == -1:

            return None

        parsed = json.loads(
            raw_text[json_start:]
        )

        return parsed

    except Exception:

        try:

            braces = 0
            parsed_text = ""

            for character in raw_text:

                if character == "{":

                    braces += 1

                if braces > 0:

                    parsed_text += character

                if character == "}":

                    braces -= 1

                    if braces == 0:

                        break

            if parsed_text:

                return json.loads(
                    parsed_text
                )

        except Exception:

            return None

    return None

# =============================================================
# BUILD FOLLOW-UP QUESTIONS
# =============================================================

def build_followups(

    user_query,
    retrieval_hits,
    user_context

):

    followup_questions = []

    normalized_query = (
        user_query.lower()
    )

    symptom_keywords = [

        "fever",
        "pain",
        "headache",
        "cough",
        "swelling",
        "vomiting",
        "diarrhea",
        "fatigue",
        "chest pain"
    ]

    for symptom in symptom_keywords:

        if symptom in normalized_query:

            followup_questions.append(
                f"How long has the "
                f"{symptom} been present?"
            )

            break

    if (
        "fever" in normalized_query
        or "infection" in normalized_query
    ):

        followup_questions.append(
            "Has the user taken any "
            "medications or antibiotics?"
        )

    if (
        "chest pain" in normalized_query
    ):

        followup_questions.append(
            "Is the chest pain associated "
            "with exertion or radiation "
            "to the arm or jaw?"
        )

    if len(followup_questions) == 0:

        followup_questions.append(
            "Please provide additional "
            "system details, existing "
            "conditions, and current "
            "operational issues."
        )

    unique_questions = []

    for question in followup_questions:

        if question not in unique_questions:

            unique_questions.append(question)

        if len(unique_questions) >= 2:

            break

    return unique_questions

# =============================================================
# MAIN GENERATION FUNCTION
# =============================================================

def generate_answer(

    idefics_model,
    processor,
    text_encoder,
    clip_tuple,
    text_collection,
    image_collection,
    user_query,
    local_image_path=None,
    user_context=None

):

    logging.info(
        "Running multimodal retrieval..."
    )

    # =========================================================
    # TEXT RETRIEVAL
    # =========================================================

    query_embedding = text_encoder.encode(
        [user_query],
        convert_to_numpy=True
    )

    text_results = text_collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=TOP_K_TEXT
    )

    text_hits = []

    if (
        text_results
        and "documents" in text_results
    ):

        documents = (
            text_results["documents"][0]
        )

        metadatas = (
            text_results.get(
                "metadatas",
                [[]]
            )[0]
        )

        ids = (
            text_results.get(
                "ids",
                [[]]
            )[0]
        )

        distances = (
            text_results.get(
                "distances",
                [[]]
            )[0]
        )

        for document, metadata, item_id, distance in zip(
            documents,
            metadatas,
            ids,
            distances
        ):

            text_hits.append(
                {
                    "document": document,
                    "metadata": metadata or {},
                    "distance": distance
                }
            )

    # =========================================================
    # IMAGE RETRIEVAL
    # =========================================================

    logging.info(
        "Running visual retrieval..."
    )

    (
        clip_model,
        clip_preprocess,
        clip_tokenizer
    ) = clip_tuple

    try:

        tokens = open_clip.tokenize(
            [user_query]
        ).to(DEVICE)

        with torch.no_grad():

            image_query_embedding = (
                clip_model.encode_text(tokens)
                .cpu()
                .numpy()
            )

    except Exception:

        image_query_embedding = (
            query_embedding
        )

    image_results = image_collection.query(
        query_embeddings=image_query_embedding.tolist(),
        n_results=TOP_K_IMAGE
    )

    image_hits = []

    if (
        image_results
        and "metadatas" in image_results
    ):

        documents = (
            image_results.get(
                "documents",
                [[]]
            )[0]
        )

        metadatas = (
            image_results.get(
                "metadatas",
                [[]]
            )[0]
        )

        ids = (
            image_results.get(
                "ids",
                [[]]
            )[0]
        )

        distances = (
            image_results.get(
                "distances",
                [[]]
            )[0]
        )

        for document, metadata, item_id, distance in zip(
            documents,
            metadatas,
            ids,
            distances
        ):

            image_hits.append(
                {
                    "document": document,
                    "metadata": metadata or {},
                    "distance": distance
                }
            )

    # =========================================================
    # CONFIDENCE ESTIMATION
    # =========================================================

    confidence = compute_confidence(
        text_hits
    )

    logging.info(
        f"Retrieval confidence: "
        f"{confidence:.3f}"
    )

    # =========================================================
    # CLARIFICATION DECISION
    # =========================================================

    if confidence < LOW_CONFIDENCE_THRESHOLD:

        followups = build_followups(
            user_query,
            text_hits,
            user_context or {}
        )

        return {
            "type": "clarify",
            "questions": followups,
            "confidence": confidence,
            "text_hits": text_hits,
            "image_hits": image_hits
        }

    # =========================================================
    # IMAGE PREPARATION
    # =========================================================

    send_images = []

    if (
        local_image_path
        and os.path.exists(local_image_path)
    ):

        send_images.append(
            local_image_path
        )

    for item in image_hits:

        if len(send_images) >= MAX_IMAGES_TO_SEND:

            break

        image_path = (
            item.get(
                "metadata",
                {}
            ).get("image_path")
            or item.get("image_path")
        )

        if (
            image_path
            and os.path.exists(image_path)
        ):

            send_images.append(
                image_path
            )

    logging.info(
        "Images sent to IDEFICS2:"
    )

    for image_path in send_images:

        logging.info(
            f"  {image_path}"
        )

    # =========================================================
    # BUILD PROMPT
    # =========================================================

    prompt = build_prompt(
        user_query,
        user_context or {},
        text_hits,
        image_hits,
        include_images=len(send_images)
    )

    images = (

        [
            Image.open(path)
            .convert("RGB")

            for path in send_images
        ]

        if send_images
        else None
    )

    # =========================================================
    # PROCESSOR TOKEN FIX
    # =========================================================

    try:

        inputs = processor(
            text=prompt,
            images=images,
            return_tensors="pt"
        ).to(DEVICE, torch.float16)

    except ValueError:

        logging.warning(
            "Processor image token mismatch detected."
        )

        prompt = build_prompt(
            user_query,
            user_context or {},
            text_hits,
            image_hits,
            include_images=0
        )

        inputs = processor(
            text=prompt,
            images=images,
            return_tensors="pt"
        ).to(DEVICE, torch.float16)

    # =========================================================
    # GENERATION
    # =========================================================

    with torch.no_grad():

        outputs = idefics_model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False
        )

        answer = processor.decode(
            outputs[0],
            skip_special_tokens=True
        )

    # =========================================================
    # JSON PARSING
    # =========================================================

    parsed_output = try_parse_json(
        answer
    )

    if (
        parsed_output
        and isinstance(parsed_output, dict)
        and "clarify" in parsed_output
    ):

        return {
            "type": "clarify",
            "questions": parsed_output[
                "clarify"
            ],
            "raw": answer,
            "confidence": confidence
        }

    return {
        "type": "answer",
        "text": answer,
        "raw": answer,
        "confidence": confidence,
        "text_hits": text_hits,
        "image_hits": image_hits
    }

# =============================================================
# MAIN INTERACTIVE LOOP
# =============================================================

def main():

    logging.info(
        "=== SkyLens AI Multimodal Pipeline ==="
    )

    (
        text_encoder,
        clip_tuple
    ) = load_retrieval_encoders()

    idefics_model, processor = (
        load_idefics()
    )

    (
        client,
        text_collection,
        image_collection
    ) = connect_chroma()

    user_memory = {}

    while True:

        query = input(
            "\nEnter query "
            "(or type 'exit'): "
        ).strip()

        if query.lower() in (
            "exit",
            "quit"
        ):

            break

        image_path = input(
            "Optional image path "
            "(press Enter to skip): "
        ).strip()

        image_path = (
            image_path
            if image_path
            else None
        )

        try:

            response = generate_answer(
                idefics_model,
                processor,
                text_encoder,
                clip_tuple,
                text_collection,
                image_collection,
                query,
                local_image_path=image_path,
                user_context=user_memory
            )

        except Exception:

            logging.exception(
                "Fatal pipeline error:"
            )

            continue

        # =====================================================
        # CLARIFICATION
        # =====================================================

        if response["type"] == "clarify":

            print(
                "\nAssistant requests clarification "
                f"(confidence {response.get('confidence', 0.0):.2f}):"
            )

            for index, question in enumerate(
                response["questions"],
                start=1
            ):

                print(
                    f"Q{index}. {question}"
                )

            for index, question in enumerate(
                response["questions"],
                start=1
            ):

                answer = input(
                    f"Answer Q{index}: "
                ).strip()

                user_memory[
                    f"clarification_{index}"
                ] = answer

            print(
                "\nRe-running generation "
                "with updated context..."
            )

            second_response = generate_answer(
                idefics_model,
                processor,
                text_encoder,
                clip_tuple,
                text_collection,
                image_collection,
                query,
                local_image_path=image_path,
                user_context=user_memory
            )

            if second_response["type"] == "answer":

                print(
                    "\n================================================="
                )

                print(
                    " SkyLens AI - Final Response "
                )

                print(
                    "=================================================\n"
                )

                print(
                    second_response["text"]
                )

        # =====================================================
        # FINAL ANSWER
        # =====================================================

        else:

            print(
                "\n================================================="
            )

            print(
                " SkyLens AI - Final Response "
            )

            print(
                "=================================================\n"
            )

            print(response["text"])

    logging.info(
        "Session ended."
    )

# =============================================================
# ENTRY POINT
# =============================================================

if __name__ == "__main__":

    main()
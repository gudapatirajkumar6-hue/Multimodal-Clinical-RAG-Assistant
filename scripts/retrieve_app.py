# =============================================================
# SkyLens AI - Hybrid Retrieval Engine
# =============================================================
# This module supports:
#
# 1. Semantic text retrieval
# 2. Image similarity retrieval
# 3. Multimodal vector search
# 4. ChromaDB integration
# 5. CLIP-based visual retrieval
#
# =============================================================

import os
import torch
import logging
import chromadb

from PIL import Image

from sentence_transformers import (
    SentenceTransformer
)

from transformers import (
    CLIPProcessor,
    CLIPModel
)

# =============================================================
# CONFIGURATION
# =============================================================

DB_PATH = "../output_db"

COLLECTION_NAME = (
    "enterprise_multimodal_knowledge_base"
)

TEXT_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

IMAGE_MODEL_NAME = (
    "openai/clip-vit-base-patch32"
)

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

TOP_K_TEXT = 5
TOP_K_IMAGE = 5

# =============================================================
# LOGGER
# =============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("SkyLensAI")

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
        "Loading CLIP image encoder..."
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
        "All retrieval models loaded successfully."
    )

    return (
        text_model,
        clip_model,
        clip_processor
    )

# =============================================================
# CONNECT TO CHROMADB
# =============================================================

def connect_vector_database():

    logger.info(
        "Connecting to ChromaDB..."
    )

    client = chromadb.PersistentClient(
        path=DB_PATH
    )

    collection = client.get_collection(
        COLLECTION_NAME
    )

    logger.info(
        f"Connected to collection: "
        f"{COLLECTION_NAME}"
    )

    logger.info(
        f"Indexed vectors: "
        f"{collection.count()}"
    )

    return client, collection

# =============================================================
# TEXT RETRIEVAL
# =============================================================

def semantic_text_search(
    query,
    collection,
    text_model
):

    logger.info(
        f"Running text retrieval for query: "
        f"{query}"
    )

    query_embedding = text_model.encode(
        [query],
        convert_to_numpy=True
    )

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=TOP_K_TEXT,
        where={
            "content_type": "text"
        }
    )

    return results

# =============================================================
# IMAGE RETRIEVAL USING TEXT QUERY
# =============================================================

def semantic_image_search(
    query,
    collection,
    clip_model,
    clip_processor
):

    logger.info(
        f"Running image retrieval for query: "
        f"{query}"
    )

    inputs = clip_processor(
        text=[query],
        return_tensors="pt",
        padding=True
    ).to(DEVICE)

    with torch.no_grad():

        query_embedding = (
            clip_model
            .get_text_features(**inputs)
            .cpu()
            .numpy()
        )

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=TOP_K_IMAGE,
        where={
            "content_type": "image"
        }
    )

    return results

# =============================================================
# IMAGE-TO-IMAGE SIMILARITY SEARCH
# =============================================================

def search_by_uploaded_image(
    image_path,
    collection,
    clip_model,
    clip_processor
):

    logger.info(
        f"Running visual similarity search "
        f"for image: {image_path}"
    )

    image = Image.open(
        image_path
    ).convert("RGB")

    inputs = clip_processor(
        images=image,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():

        query_embedding = (
            clip_model
            .get_image_features(**inputs)
            .cpu()
            .numpy()
        )

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=TOP_K_IMAGE,
        where={
            "content_type": "image"
        }
    )

    return results

# =============================================================
# DISPLAY TEXT RESULTS
# =============================================================

def display_text_results(results):

    print("\n=================================================")
    print(" Top Semantic Text Results ")
    print("=================================================\n")

    documents = results.get(
        "documents",
        [[]]
    )[0]

    metadatas = results.get(
        "metadatas",
        [[]]
    )[0]

    if not documents:

        print("No matching text results found.\n")
        return

    for index, document in enumerate(
        documents
    ):

        metadata = metadatas[index]

        print(f"Result {index + 1}")
        print(
            f"Source File : "
            f"{metadata.get('source_file')}"
        )

        print(
            f"Section     : "
            f"{metadata.get('section_title')}"
        )

        print(
            f"Page Number : "
            f"{metadata.get('page_number')}"
        )

        print(
            f"Content     : "
            f"{document[:300]}...\n"
        )

# =============================================================
# DISPLAY IMAGE RESULTS
# =============================================================

def display_image_results(results):

    print("\n=================================================")
    print(" Top Visual Retrieval Results ")
    print("=================================================\n")

    metadatas = results.get(
        "metadatas",
        [[]]
    )[0]

    if not metadatas:

        print("No matching image results found.\n")
        return

    for index, metadata in enumerate(
        metadatas
    ):

        print(f"Result {index + 1}")
        print(
            f"Source File : "
            f"{metadata.get('source_file')}"
        )

        print(
            f"Section     : "
            f"{metadata.get('section_title')}"
        )

        print(
            f"Image Path  : "
            f"{metadata.get('image_path')}"
        )

        print(
            f"Description : "
            f"{metadata.get('text_description', '')[:120]}...\n"
        )

# =============================================================
# MAIN INTERFACE
# =============================================================

def main():

    print("\n=================================================")
    print(" SkyLens AI - Hybrid Retrieval Interface ")
    print("=================================================\n")

    (
        text_model,
        clip_model,
        clip_processor
    ) = load_models()

    (
        client,
        collection
    ) = connect_vector_database()

    while True:

        print("\nOptions:\n")
        print("1. Semantic Text Query")
        print("2. Image Similarity Search")
        print("3. Exit\n")

        choice = input(
            "Enter your choice (1/2/3): "
        ).strip()

        # =====================================================
        # EXIT
        # =====================================================

        if choice == "3":

            print(
                "\nExiting SkyLens AI Retrieval Engine."
            )

            break

        # =====================================================
        # TEXT SEARCH
        # =====================================================

        elif choice == "1":

            query = input(
                "\nEnter your query: "
            ).strip()

            if not query:

                print(
                    "⚠️ Empty query detected."
                )

                continue

            text_results = semantic_text_search(
                query,
                collection,
                text_model
            )

            display_text_results(
                text_results
            )

            image_results = semantic_image_search(
                query,
                collection,
                clip_model,
                clip_processor
            )

            display_image_results(
                image_results
            )

        # =====================================================
        # IMAGE SEARCH
        # =====================================================

        elif choice == "2":

            image_path = input(
                "\nEnter full image path: "
            ).strip()

            if not os.path.exists(
                image_path
            ):

                print(
                    "❌ Invalid image path."
                )

                continue

            image_results = search_by_uploaded_image(
                image_path,
                collection,
                clip_model,
                clip_processor
            )

            display_image_results(
                image_results
            )

        # =====================================================
        # INVALID OPTION
        # =====================================================

        else:

            print(
                "⚠️ Invalid option selected."
            )

# =============================================================
# ENTRY POINT
# =============================================================

if __name__ == "__main__":
    main()
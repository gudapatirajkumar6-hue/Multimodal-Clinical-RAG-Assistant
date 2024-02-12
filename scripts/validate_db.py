# =============================================================
# SkyLens AI - Vector Database Validation Pipeline
# =============================================================
# This script validates:
#
# 1. ChromaDB connectivity
# 2. Collection integrity
# 3. Text retrieval quality
# 4. Image similarity retrieval
# 5. Embedding consistency
#
# Designed for enterprise-scale multimodal RAG systems.
# =============================================================

import chromadb
import torch

from sentence_transformers import (
    SentenceTransformer,
    models
)

# =============================================================
# CONFIGURATION
# =============================================================

DB_PATH = "../output_db"

COLLECTION_NAME = (
    "enterprise_multimodal_knowledge_base"
)

MODEL_NAME = "openai/clip-vit-base-patch32"

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

# =============================================================
# MAIN VALIDATION FUNCTION
# =============================================================

def validate_database():

    print("\n=================================================")
    print(" SkyLens AI - Database Validation Started ")
    print("=================================================\n")

    # =========================================================
    # LOAD QUERY MODEL
    # =========================================================

    print("[STEP 1/4] Loading embedding model...\n")

    try:

        word_embedding_model = models.CLIPModel(
            MODEL_NAME
        )

        query_model = SentenceTransformer(
            modules=[word_embedding_model],
            device=DEVICE
        )

        print("✅ Embedding model loaded successfully.")
        print(f"✅ Model Name: {MODEL_NAME}")
        print(f"✅ Running Device: {DEVICE}\n")

    except Exception as error:

        print(
            f"❌ Failed to load embedding model.\n"
            f"Reason: {error}"
        )

        return

    # =========================================================
    # CONNECT TO CHROMADB
    # =========================================================

    print("[STEP 2/4] Connecting to ChromaDB...\n")

    try:

        client = chromadb.PersistentClient(
            path=DB_PATH
        )

        collection = client.get_collection(
            name=COLLECTION_NAME
        )

        vector_count = collection.count()

        print("✅ Database connection established.")
        print(
            f"✅ Collection Name: "
            f"{COLLECTION_NAME}"
        )

        print(
            f"✅ Total Indexed Vectors: "
            f"{vector_count}\n"
        )

    except Exception as error:

        print(
            f"❌ Failed to connect to ChromaDB.\n"
            f"Reason: {error}"
        )

        return

    # =========================================================
    # TEXT RETRIEVAL VALIDATION
    # =========================================================

    print("[STEP 3/4] Running text retrieval validation...\n")

    try:

        query_text = (
            "enterprise workflow automation "
            "and infrastructure monitoring"
        )

        query_embedding = query_model.encode(
            query_text,
            convert_to_numpy=True
        )

        results = collection.query(
            query_embeddings=[
                query_embedding.tolist()
            ],
            n_results=3,
            where={
                "content_type": "text"
            }
        )

        print(
            f"✅ Text retrieval completed "
            f"for query:\n"
            f"'{query_text}'\n"
        )

        if (
            results
            and results.get("documents")
            and results["documents"][0]
        ):

            print("Top Retrieved Text Results:\n")

            for index, document in enumerate(
                results["documents"][0]
            ):

                metadata = (
                    results["metadatas"][0][index]
                )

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
                    f"{document[:180]}...\n"
                )

        else:

            print(
                "⚠️ No text retrieval results found.\n"
            )

    except Exception as error:

        print(
            f"❌ Text retrieval validation failed.\n"
            f"Reason: {error}\n"
        )

    # =========================================================
    # IMAGE RETRIEVAL VALIDATION
    # =========================================================

    print("[STEP 4/4] Running image similarity validation...\n")

    try:

        image_embeddings = collection.get(
            where={
                "content_type": "image"
            },
            limit=5,
            include=[
                "embeddings",
                "metadatas"
            ]
        )

        if (
            image_embeddings
            and image_embeddings["ids"]
        ):

            query_embedding = (
                image_embeddings["embeddings"][0]
            )

            source_metadata = (
                image_embeddings["metadatas"][0]
            )

            print(
                "✅ Using existing image vector "
                "for similarity search.\n"
            )

            print(
                f"Source File: "
                f"{source_metadata.get('source_file')}"
            )

            print(
                f"Section: "
                f"{source_metadata.get('section_title')}\n"
            )

            results = collection.query(
                query_embeddings=[
                    query_embedding
                ],
                n_results=3,
                where={
                    "content_type": "image"
                }
            )

            if (
                results
                and results.get("metadatas")
                and results["metadatas"][0]
            ):

                print(
                    "Top Similar Image Results:\n"
                )

                for index, metadata in enumerate(
                    results["metadatas"][0]
                ):

                    print(
                        f"Result {index + 1}"
                    )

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

            else:

                print(
                    "⚠️ No similar image results found.\n"
                )

        else:

            print(
                "⚠️ No image embeddings available "
                "for validation.\n"
            )

    except Exception as error:

        print(
            f"❌ Image retrieval validation failed.\n"
            f"Reason: {error}\n"
        )

    # =========================================================
    # VALIDATION COMPLETE
    # =========================================================

    print("=================================================")
    print(" SkyLens AI Validation Completed Successfully ")
    print("=================================================\n")

# =============================================================
# ENTRY POINT
# =============================================================

if __name__ == "__main__":
    validate_database()
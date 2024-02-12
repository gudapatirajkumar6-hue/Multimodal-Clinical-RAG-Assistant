# =============================================================
# SkyLens AI - Advanced Database Validation Script
# =============================================================
# Debug & Validation Utility for:
#
# 1. ChromaDB connectivity
# 2. Collection validation
# 3. Embedding model loading
# 4. Semantic retrieval testing
# 5. Runtime diagnostics
#
# =============================================================

print("\n=================================================")
print(" SkyLens AI - Validation Script Starting ")
print("=================================================\n")

# =============================================================
# IMPORTS
# =============================================================

print("[STEP 1/6] Importing required libraries...\n")

try:

    import chromadb
    import torch

    from sentence_transformers import (
        SentenceTransformer,
        models
    )

    print("✅ All libraries imported successfully.\n")

except Exception as error:

    print(
        f"❌ Failed to import libraries.\n"
        f"Reason: {error}"
    )

    raise

# =============================================================
# CONFIGURATION
# =============================================================

print("[STEP 2/6] Initializing configuration...\n")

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

print(f"✅ Database Path   : {DB_PATH}")
print(f"✅ Collection Name : {COLLECTION_NAME}")
print(f"✅ Model Name      : {MODEL_NAME}")
print(f"✅ Runtime Device  : {DEVICE}\n")

# =============================================================
# VALIDATION FUNCTION
# =============================================================

def validate_database():

    print("=================================================")
    print(" Running SkyLens AI Validation ")
    print("=================================================\n")

    # =========================================================
    # LOAD EMBEDDING MODEL
    # =========================================================

    print("[STEP 3/6] Loading embedding model...\n")

    try:

        clip_embedding_model = (
            models.CLIPModel(MODEL_NAME)
        )

        query_model = SentenceTransformer(
            modules=[clip_embedding_model],
            device=DEVICE
        )

        print(
            "✅ CLIP embedding model "
            "loaded successfully."
        )

    except Exception as error:

        print(
            f"❌ Failed to load embedding model.\n"
            f"Reason: {error}\n"
        )

        return

    # =========================================================
    # CONNECT TO CHROMADB
    # =========================================================

    print("\n[STEP 4/6] Connecting to ChromaDB...\n")

    try:

        client = chromadb.PersistentClient(
            path=DB_PATH
        )

        print(
            "✅ ChromaDB client initialized."
        )

        collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=None
        )

        print(
            "✅ Collection retrieved successfully."
        )

        total_vectors = collection.count()

        print(
            f"✅ Indexed Vector Count: "
            f"{total_vectors}\n"
        )

    except Exception as error:

        print(
            f"❌ Failed to connect to database.\n"
            f"Reason: {error}\n"
        )

        return

    # =========================================================
    # TEXT RETRIEVAL TEST
    # =========================================================

    print("[STEP 5/6] Running semantic retrieval test...\n")

    try:

        query_text = (
            "enterprise infrastructure "
            "monitoring and automation"
        )

        print(
            f"Encoding Query:\n"
            f"{query_text}\n"
        )

        query_embedding = query_model.encode(
            query_text,
            convert_to_numpy=True
        )

        print(
            "✅ Query embedding generated."
        )

        print(
            "Running vector similarity search...\n"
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
            "✅ Vector search completed."
        )

        # =====================================================
        # DISPLAY RESULTS
        # =====================================================

        if (
            results
            and results.get("documents")
            and results["documents"][0]
        ):

            print(
                "\nTop Retrieved Results:\n"
            )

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
                    f"{document[:200]}...\n"
                )

        else:

            print(
                "⚠️ Query executed successfully "
                "but returned no matching results.\n"
            )

    except Exception as error:

        print(
            f"❌ Semantic retrieval failed.\n"
            f"Reason: {error}\n"
        )

    # =========================================================
    # GPU VALIDATION
    # =========================================================

    print("[STEP 6/6] Runtime environment validation...\n")

    try:

        if torch.cuda.is_available():

            print(
                f"✅ CUDA Version : "
                f"{torch.version.cuda}"
            )

            print(
                f"✅ GPU Device   : "
                f"{torch.cuda.get_device_name(0)}"
            )

        else:

            print(
                "⚠️ CUDA not available. "
                "Running on CPU."
            )

    except Exception as error:

        print(
            f"⚠️ GPU validation warning.\n"
            f"Reason: {error}"
        )

    # =========================================================
    # FINAL STATUS
    # =========================================================

    print("\n=================================================")
    print(" SkyLens AI Validation Completed ")
    print("=================================================\n")

# =============================================================
# ENTRY POINT
# =============================================================

if __name__ == "__main__":

    print(
        "Starting main validation workflow...\n"
    )

    validate_database()

    print(
        "\nSkyLens AI validation pipeline finished."
    )

else:

    print(
        "Validation module imported successfully."
    )
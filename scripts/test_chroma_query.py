# =============================================================
# SkyLens AI - ChromaDB Query Validation Script
# =============================================================
# This script validates:
#
# 1. Retrieval encoder loading
# 2. ChromaDB connectivity
# 3. Embedding generation
# 4. Vector query execution
# 5. Semantic retrieval results
#
# =============================================================

from multimodal_pipeline import (
    load_retrieval_engine,
    connect_vector_database,
    convert_embeddings_to_list
)

# =============================================================
# LOAD RETRIEVAL COMPONENTS
# =============================================================

print("\n=================================================")
print(" SkyLens AI - ChromaDB Query Test Started ")
print("=================================================\n")

print("[STEP 1/5] Loading retrieval engine...\n")

try:

    (
        text_encoder,
        clip_model,
        clip_tokenizer,
        clip_transforms
    ) = load_retrieval_engine()

    print("✅ Retrieval engine loaded successfully.\n")

except Exception as error:

    print(
        f"❌ Failed to load retrieval engine.\n"
        f"Reason: {error}"
    )

    raise

# =============================================================
# CONNECT TO CHROMADB
# =============================================================

print("[STEP 2/5] Connecting to vector database...\n")

try:

    (
        client,
        multimodal_collection
    ) = connect_vector_database()

    print("✅ ChromaDB connection established.")
    print(
        f"✅ Collection Name: "
        f"{multimodal_collection.name}\n"
    )

except Exception as error:

    print(
        f"❌ Failed to connect to ChromaDB.\n"
        f"Reason: {error}"
    )

    raise

# =============================================================
# GENERATE QUERY EMBEDDING
# =============================================================

print("[STEP 3/5] Generating semantic embeddings...\n")

query = (
    "enterprise infrastructure automation "
    "and monitoring workflows"
)

print(f"Query Text:\n{query}\n")

try:

    embedding = text_encoder.encode(
        [query],
        convert_to_numpy=True
    )

    embedding_list = convert_embeddings_to_list(
        embedding
    )

    print("✅ Embedding generation successful.")
    print(
        f"✅ Embedding Shape: "
        f"{len(embedding_list)} x "
        f"{len(embedding_list[0])}\n"
    )

except Exception as error:

    print(
        f"❌ Embedding generation failed.\n"
        f"Reason: {error}"
    )

    raise

# =============================================================
# EXECUTE VECTOR SEARCH
# =============================================================

print("[STEP 4/5] Executing vector similarity search...\n")

try:

    results = multimodal_collection.query(
        query_embeddings=embedding_list,
        n_results=5
    )

    print("✅ Vector search completed.")
    print(
        f"✅ Response Keys: "
        f"{results.keys()}\n"
    )

except Exception as error:

    print(
        f"❌ ChromaDB query failed.\n"
        f"Reason: {error}"
    )

    raise

# =============================================================
# DISPLAY RESULTS
# =============================================================

print("[STEP 5/5] Displaying retrieved results...\n")

documents = results.get(
    "documents",
    [[]]
)[0]

metadatas = results.get(
    "metadatas",
    [[]]
)[0]

if documents:

    print("Top Retrieval Results:\n")

    for index, document in enumerate(documents):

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
            f"Content     : "
            f"{document[:180]}...\n"
        )

else:

    print("⚠️ No matching documents found.\n")

# =============================================================
# FINAL STATUS
# =============================================================

print("=================================================")
print(" SkyLens AI - Query Validation Successful ")
print("=================================================\n")
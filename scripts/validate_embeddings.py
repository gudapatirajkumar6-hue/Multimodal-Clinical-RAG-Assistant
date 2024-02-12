import chromadb
import torch
import logging
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel

# =========================================================
# SkyLens AI - Embedding Validation & Retrieval Test
# =========================================================

# ======================= CONFIG ==========================

TEXT_COLLECTION_NAME = "enterprise_text_collection"
IMAGE_COLLECTION_NAME = "enterprise_image_collection"

CHROMA_DB_PATH = "../output_db"

TEXT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
IMAGE_MODEL_NAME = "openai/clip-vit-base-patch32"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ======================= LOGGER ==========================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("SkyLensAI")

# ======================= LOAD MODELS =====================

def load_models():
    logger.info("Loading embedding models...")

    logger.info(f"Loading text model: {TEXT_MODEL_NAME}")
    text_model = SentenceTransformer(
        TEXT_MODEL_NAME,
        device=DEVICE
    )

    logger.info(f"Loading image model: {IMAGE_MODEL_NAME}")
    image_model = CLIPModel.from_pretrained(
        IMAGE_MODEL_NAME
    ).to(DEVICE)

    image_processor = CLIPProcessor.from_pretrained(
        IMAGE_MODEL_NAME
    )

    logger.info("Embedding models loaded successfully.")

    return text_model, image_model, image_processor

# ======================= DATABASE VALIDATION =====================

def validate_vector_database(client):

    logger.info("Validating ChromaDB collections...")

    collections = [c.name for c in client.list_collections()]

    logger.info(f"Available collections: {collections}")

    if TEXT_COLLECTION_NAME not in collections:
        raise ValueError(
            f"Text collection '{TEXT_COLLECTION_NAME}' not found."
        )

    if IMAGE_COLLECTION_NAME not in collections:
        raise ValueError(
            f"Image collection '{IMAGE_COLLECTION_NAME}' not found."
        )

    text_collection = client.get_collection(
        TEXT_COLLECTION_NAME
    )

    image_collection = client.get_collection(
        IMAGE_COLLECTION_NAME
    )

    logger.info(
        f"Text collection vectors: {text_collection.count()}"
    )

    logger.info(
        f"Image collection vectors: {image_collection.count()}"
    )

    return text_collection, image_collection

# ======================= SAMPLE VALIDATION =====================

def validate_sample_embeddings(
    text_collection,
    image_collection
):

    logger.info("Validating sample embeddings...")

    # ================= TEXT SAMPLE =================

    text_sample = text_collection.get(
        limit=1,
        include=[
            "embeddings",
            "documents",
            "metadatas"
        ]
    )

    if (
        text_sample.get("embeddings")
        and len(text_sample["embeddings"]) > 0
    ):

        text_embedding = text_sample["embeddings"][0]

        logger.info(
            f"Text embedding dimension: "
            f"{len(text_embedding)}"
        )

        logger.info(
            f"Text metadata: "
            f"{text_sample['metadatas'][0]}"
        )

    else:
        logger.warning(
            "No text embeddings found."
        )

    # ================= IMAGE SAMPLE =================

    image_sample = image_collection.get(
        limit=1,
        include=[
            "embeddings",
            "documents",
            "metadatas"
        ]
    )

    if (
        image_sample.get("embeddings")
        and len(image_sample["embeddings"]) > 0
    ):

        image_embedding = image_sample["embeddings"][0]

        logger.info(
            f"Image embedding dimension: "
            f"{len(image_embedding)}"
        )

        logger.info(
            f"Image metadata: "
            f"{image_sample['metadatas'][0]}"
        )

    else:
        logger.warning(
            "No image embeddings found."
        )

# ======================= RETRIEVAL TEST =====================

def run_retrieval_test(
    text_model,
    image_model,
    image_processor,
    text_collection,
    image_collection
):

    logger.info("Running multimodal retrieval test...")

    query = (
        "enterprise workflow automation "
        "and system architecture"
    )

    logger.info(f"Test Query: {query}")

    # ================= TEXT RETRIEVAL =================

    text_embedding = text_model.encode(
        [query],
        convert_to_numpy=True
    )[0]

    text_results = text_collection.query(
        query_embeddings=[text_embedding],
        n_results=5
    )

    logger.info("Top text retrieval results:")

    for index, document in enumerate(
        text_results["documents"][0]
    ):

        metadata = text_results["metadatas"][0][index]

        logger.info(
            f"[{index + 1}] "
            f"Section: {metadata.get('section_title')}"
        )

        logger.info(
            f"Source: {metadata.get('source')}"
        )

        logger.info(
            f"Content Preview: "
            f"{document[:200]}...\n"
        )

    # ================= IMAGE RETRIEVAL =================

    clip_inputs = image_processor(
        text=[query],
        images=None,
        return_tensors="pt",
        padding=True
    ).to(DEVICE)

    with torch.no_grad():
        clip_features = image_model.get_text_features(
            **clip_inputs
        )

    clip_embedding = (
        clip_features.cpu().numpy()[0]
    )

    image_results = image_collection.query(
        query_embeddings=[clip_embedding],
        n_results=3
    )

    logger.info("Top image retrieval results:")

    for index, metadata in enumerate(
        image_results["metadatas"][0]
    ):

        logger.info(
            f"[{index + 1}] "
            f"Section: {metadata.get('section_title')}"
        )

        logger.info(
            f"Image Path: "
            f"{metadata.get('image_path')}"
        )

        logger.info(
            f"Source: "
            f"{metadata.get('source')}\n"
        )

# ======================= MAIN =====================

def main():

    logger.info(
        "========================================"
    )

    logger.info(
        "SkyLens AI Validation Pipeline Started"
    )

    logger.info(
        "========================================"
    )

    logger.info(
        f"Running on device: {DEVICE}"
    )

    client = chromadb.PersistentClient(
        path=CHROMA_DB_PATH
    )

    (
        text_model,
        image_model,
        image_processor
    ) = load_models()

    (
        text_collection,
        image_collection
    ) = validate_vector_database(client)

    validate_sample_embeddings(
        text_collection,
        image_collection
    )

    run_retrieval_test(
        text_model,
        image_model,
        image_processor,
        text_collection,
        image_collection
    )

    logger.info(
        "========================================"
    )

    logger.info(
        "Validation completed successfully."
    )

    logger.info(
        "========================================"
    )

# ======================= ENTRY =====================

if __name__ == "__main__":
    main()
import streamlit as st
from PIL import Image
import os
import json
import time
import uuid
import traceback

from multimodal_pipeline import (
    load_multimodal_model,
    load_retrieval_engine,
    retrieve_context,
    build_multimodal_prompt,
    generate_response,
    load_session,
    save_session,
    DEVICE
)

# =============================================================
# SKYLENS AI - MULTIMODAL RAG DASHBOARD
# =============================================================

st.set_page_config(
    page_title="SkyLens AI",
    page_icon="🧠",
    layout="wide"
)

# =============================================================
# HEADER
# =============================================================

st.title("🧠 SkyLens AI – Multimodal Retrieval Platform")

st.markdown(
    """
Enterprise-grade multimodal AI assistant capable of:

- Semantic document retrieval
- Visual similarity search
- Context-aware reasoning
- Image + text understanding
- Retrieval-grounded AI responses
"""
)

# =============================================================
# HELPERS
# =============================================================

def safe_json_parser(raw_output):

    try:
        return json.loads(raw_output)

    except Exception:

        try:
            start = raw_output.find("{")
            end = raw_output.rfind("}") + 1

            if start != -1 and end != -1:
                return json.loads(
                    raw_output[start:end]
                )

        except Exception:
            pass

    return {
        "final_answer": raw_output
    }

# =============================================================
# MODEL INITIALIZATION
# =============================================================

@st.cache_resource
def initialize_models():

    st.info(
        "🔄 Initializing AI models... "
        "First startup may take several minutes."
    )

    # =========================================================
    # LOAD MULTIMODAL MODEL
    # =========================================================

    processor, multimodal_model, local_loaded = (
        load_multimodal_model(
            "/teamspace/studios/this_studio/.cache/huggingface/hub/"
            "models--HuggingFaceM4--idefics2-8b/snapshots/"
            "2c42686c57fe21cf0348c9ce1077d094b72e7698"
        )
    )

    # =========================================================
    # LOAD RETRIEVAL COMPONENTS
    # =========================================================

    (
        text_encoder,
        clip_model,
        clip_tokenizer,
        clip_transforms
    ) = load_retrieval_engine()

    # =========================================================
    # FORCE RETRIEVAL MODELS TO CPU
    # =========================================================

    import torch

    try:

        clip_model = clip_model.to("cpu").eval()

        text_encoder.to("cpu")

        torch.cuda.empty_cache()

    except Exception as error:

        st.warning(
            f"⚠️ Could not move retrieval models "
            f"to CPU.\nReason: {error}"
        )

    # =========================================================
    # CONNECT TO CHROMADB
    # =========================================================

    import chromadb

    try:

        DB_PATH = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "../output_db"
            )
        )

        st.write(f"📁 ChromaDB Path: {DB_PATH}")

        client = chromadb.PersistentClient(
            path=DB_PATH
        )

        collection_names = [
            collection.name
            for collection in client.list_collections()
        ]

        multimodal_collection = (
            client.get_collection(
                "enterprise_multimodal_knowledge_base"
            )
            if (
                "enterprise_multimodal_knowledge_base"
                in collection_names
            )
            else None
        )

        st.success(
            "✅ ChromaDB connection established."
        )

    except Exception as error:

        st.warning(
            "⚠️ Failed to connect to ChromaDB."
        )

        st.code(str(error))

        client = None
        multimodal_collection = None

    return (
        processor,
        multimodal_model,
        text_encoder,
        clip_model,
        clip_tokenizer,
        clip_transforms,
        multimodal_collection
    )

# =============================================================
# LOAD MODELS
# =============================================================

try:

    (
        processor,
        multimodal_model,
        text_encoder,
        clip_model,
        clip_tokenizer,
        clip_transforms,
        multimodal_collection
    ) = initialize_models()

except Exception as error:

    st.error(
        f"❌ Model initialization failed:\n{error}"
    )

    st.code(traceback.format_exc())

    st.stop()

# =============================================================
# SESSION MANAGEMENT
# =============================================================

if "session_id" not in st.session_state:

    st.session_state.session_id = (
        str(uuid.uuid4())[:8]
    )

session_id = st.session_state.session_id

session = load_session(session_id)

st.sidebar.success(
    f"Session ID: {session_id}"
)

# =============================================================
# USER INPUT
# =============================================================

st.subheader("💬 Ask Your Query")

user_query = st.text_area(
    "Enter your question:",
    height=140,
    placeholder=(
        "Example: Explain the architecture "
        "workflow shown in this image."
    )
)

uploaded_image = st.file_uploader(
    "Optional: Upload an image",
    type=["jpg", "jpeg", "png"]
)

run_button = st.button(
    "🚀 Run AI Inference"
)

# =============================================================
# MAIN EXECUTION
# =============================================================

if run_button:

    if not user_query.strip():

        st.warning(
            "Please enter a query first."
        )

        st.stop()

    with st.spinner(
        "Running multimodal retrieval "
        "and inference pipeline..."
    ):

        # =====================================================
        # RETRIEVAL
        # =====================================================

        if not multimodal_collection:

            retrieved_text = []
            retrieved_images = []

        else:

            try:

                (
                    retrieved_text,
                    retrieved_images
                ) = retrieve_context(
                    user_query,
                    text_encoder,
                    clip_model,
                    clip_tokenizer,
                    multimodal_collection
                )

            except Exception as error:

                st.error(
                    f"Retrieval pipeline failed:\n{error}"
                )

                st.code(traceback.format_exc())

                retrieved_text = []
                retrieved_images = []

        # =====================================================
        # DISPLAY RETRIEVED TEXT
        # =====================================================

        st.subheader(
            "📚 Retrieved Context"
        )

        if retrieved_text:

            for index, item in enumerate(
                retrieved_text
            ):

                st.markdown(
                    f"""
### Result {index + 1}

{item.get("document", "")[:1200]}...
"""
                )

        else:

            st.info(
                "No relevant textual context found."
            )

        # =====================================================
        # DISPLAY RETRIEVED IMAGES
        # =====================================================

        st.subheader(
            "🖼️ Retrieved Visual Results"
        )

        if retrieved_images:

            columns = st.columns(3)

            for index, item in enumerate(
                retrieved_images
            ):

                image_path = (
                    item.get("image_path")
                    or item.get("path")
                )

                with columns[index % 3]:

                    if (
                        image_path
                        and os.path.exists(image_path)
                    ):

                        st.image(
                            Image.open(image_path),
                            caption=os.path.basename(
                                image_path
                            ),
                            use_container_width=True
                        )

                    else:

                        st.warning(
                            f"Missing image:\n"
                            f"{image_path}"
                        )

        else:

            st.info(
                "No visual matches found."
            )

        # =====================================================
        # USER UPLOADED IMAGE
        # =====================================================

        user_images = []

        if uploaded_image:

            try:

                image = Image.open(
                    uploaded_image
                ).convert("RGB")

                user_images.append(image)

                st.subheader(
                    "📤 Uploaded Image"
                )

                st.image(
                    image,
                    use_container_width=True
                )

            except Exception as error:

                st.error(
                    f"Image processing failed:\n{error}"
                )

        # =====================================================
        # PROMPT GENERATION
        # =====================================================

        session_context = session.get(
            "context",
            {}
        )

        prompt = build_multimodal_prompt(
            user_query,
            session_context,
            retrieved_text,
            retrieved_images
        )

        # =====================================================
        # MODEL GENERATION
        # =====================================================

        try:

            raw_output = generate_response(
                processor,
                multimodal_model,
                prompt,
                images=user_images or None
            )

        except Exception as error:

            st.error(
                f"Inference generation failed:\n{error}"
            )

            st.code(traceback.format_exc())

            raw_output = (
                "ERROR: Inference generation failed."
            )

        # =====================================================
        # RAW OUTPUT
        # =====================================================

        st.subheader(
            "🧾 Full Model Output"
        )

        st.code(
            raw_output.strip(),
            language="text"
        )

        # =====================================================
        # STRUCTURED OUTPUT
        # =====================================================

        parsed_output = safe_json_parser(
            raw_output
        )

        st.subheader(
            "✅ Final AI Response"
        )

        st.markdown(
            parsed_output.get(
                "final_answer",
                raw_output
            )
        )

        # =====================================================
        # CLARIFICATIONS
        # =====================================================

        if "clarify" in parsed_output:

            st.warning(
                "Additional clarification requested:"
            )

            for question in parsed_output[
                "clarify"
            ]:

                st.write(f"- {question}")

        # =====================================================
        # SAVE SESSION
        # =====================================================

        session.setdefault(
            "history",
            []
        ).append(
            {
                "query": user_query,
                "response": parsed_output.get(
                    "final_answer",
                    raw_output
                ),
                "timestamp": time.time()
            }
        )

        try:

            save_session(
                session_id,
                session
            )

        except Exception:

            st.warning(
                "Session history could not be saved."
            )

# =============================================================
# DEFAULT SCREEN
# =============================================================

else:

    st.info(
        "Enter a query and click "
        "'Run AI Inference' to begin."
    )
# =============================================================
# SkyLens AI - OpenCLIP Embedding Validation
# =============================================================
#
# This script validates:
#
# • OpenCLIP model loading
# • GPU initialization
# • Text tokenization
# • CLIP text embedding generation
# • Embedding dimensionality
#
# =============================================================

import torch

from open_clip import (
    create_model_and_transforms,
    get_tokenizer
)

# =============================================================
# DEVICE CONFIGURATION
# =============================================================

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("\n=================================================")
print(" SkyLens AI - OpenCLIP Validation ")
print("=================================================\n")

print(f"Runtime Device: {DEVICE}\n")

# =============================================================
# LOAD OPENCLIP MODEL
# =============================================================

print("[STEP 1/4] Loading OpenCLIP model...\n")

try:

    (
        clip_model,
        clip_preprocess_train,
        clip_preprocess_validation
    ) = create_model_and_transforms(
        "ViT-B-32",
        pretrained="openai"
    )

    clip_model = (
        clip_model
        .eval()
        .to(DEVICE)
    )

    print(
        "✅ OpenCLIP model loaded successfully."
    )

except Exception as error:

    print(
        f"❌ Failed to load OpenCLIP model.\n"
        f"Reason: {error}"
    )

    raise

# =============================================================
# LOAD TOKENIZER
# =============================================================

print("\n[STEP 2/4] Initializing tokenizer...\n")

try:

    clip_tokenizer = get_tokenizer(
        "ViT-B-32"
    )

    print(
        "✅ Tokenizer initialized successfully."
    )

except Exception as error:

    print(
        f"❌ Failed to initialize tokenizer.\n"
        f"Reason: {error}"
    )

    raise

# =============================================================
# TOKENIZATION
# =============================================================

print("\n[STEP 3/4] Tokenizing input query...\n")

query_text = [
    (
        "Explain enterprise infrastructure "
        "monitoring and automated incident "
        "response workflows."
    )
]

print("Input Query:\n")

print(query_text[0])

try:

    tokens = clip_tokenizer(
        query_text
    ).to(DEVICE)

    print("\n✅ Tokenization successful.")

    print(
        f"✅ Token Tensor Shape: "
        f"{tuple(tokens.shape)}"
    )

except Exception as error:

    print(
        f"❌ Tokenization failed.\n"
        f"Reason: {error}"
    )

    raise

# =============================================================
# EMBEDDING GENERATION
# =============================================================

print("\n[STEP 4/4] Generating CLIP embeddings...\n")

try:

    with torch.no_grad():

        embeddings = (
            clip_model.encode_text(tokens)
        )

    print(
        "✅ Embedding generation successful."
    )

    print(
        f"✅ Embedding Shape: "
        f"{tuple(embeddings.shape)}"
    )

    print(
        f"✅ Embedding Device: "
        f"{embeddings.device}"
    )

except Exception as error:

    print(
        f"❌ Embedding generation failed.\n"
        f"Reason: {error}"
    )

    raise

# =============================================================
# GPU VALIDATION
# =============================================================

if torch.cuda.is_available():

    print("\n=================================================")
    print(" GPU INFORMATION ")
    print("=================================================\n")

    print(
        f"CUDA Version : "
        f"{torch.version.cuda}"
    )

    print(
        f"GPU Device   : "
        f"{torch.cuda.get_device_name(0)}"
    )

# =============================================================
# FINAL STATUS
# =============================================================

print("\n=================================================")
print(" SkyLens AI - Validation Completed ")
print("=================================================\n")
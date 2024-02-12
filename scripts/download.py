#!/usr/bin/env python3

# =============================================================
# SkyLens AI - IDEFICS2 Model Downloader
# =============================================================
#
# This utility downloads and caches:
#
# • IDEFICS2 multimodal model
# • HuggingFace processor files
# • Tokenizer configuration
# • Model shards
# • Vision-language inference assets
#
# Supports:
#
# • GPU acceleration
# • Local caching
# • Resume-safe downloads
# • Enterprise deployment setup
#
# =============================================================

import os
import torch

from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText
)

# =============================================================
# CONFIGURATION
# =============================================================

MODEL_ID = "HuggingFaceM4/idefics
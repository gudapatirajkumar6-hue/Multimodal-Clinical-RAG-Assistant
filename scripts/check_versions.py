#!/usr/bin/env python3

# =============================================================
# SkyLens AI - Environment Validation Script
# =============================================================
#
# This utility validates:
#
# • Python runtime version
# • Installed package versions
# • CUDA availability
# • GPU detection
# • PyTorch runtime configuration
# • Enterprise AI environment readiness
#
# =============================================================

import sys
import platform

# =============================================================
# SAFE PACKAGE VERSION CHECKER
# =============================================================

try:

    from importlib.metadata import (
        version,
        PackageNotFoundError
    )

except ImportError:

    from pkg_resources import (
        get_distribution
        as version
    )

    class PackageNotFoundError(Exception):
        pass

# =============================================================
# PACKAGE LIST
# =============================================================

REQUIRED_LIBRARIES = [

    "torch",
    "torchvision",
    "transformers",
    "sentence-transformers",
    "chromadb",
    "Pillow",
    "tqdm",
    "loguru",
    "streamlit",
    "ollama",
    "numpy",
    "open_clip_torch"
]

# =============================================================
# HELPER FUNCTION
# =============================================================

def fetch_package_version(

    package_name: str

):

    try:

        return version(package_name)

    except PackageNotFoundError:

        return None

    except Exception:

        return "UNKNOWN"

# =============================================================
# MAIN VALIDATION FUNCTION
# =============================================================

def validate_environment():

    print("\n=================================================")
    print(" SkyLens AI - Environment Validation ")
    print("=================================================\n")

    # =========================================================
    # PYTHON INFORMATION
    # =========================================================

    print("[SYSTEM INFORMATION]\n")

    print(
        f"🐍 Python Version : "
        f"{sys.version.split(' ')[0]}"
    )

    print(
        f"💻 Platform       : "
        f"{platform.system()} "
        f"{platform.release()}"
    )

    print(
        f"🧠 Architecture   : "
        f"{platform.machine()}"
    )

    # =========================================================
    # LIBRARY VALIDATION
    # =========================================================

    print("\n=================================================")
    print(" INSTALLED LIBRARIES ")
    print("=================================================\n")

    for library in REQUIRED_LIBRARIES:

        try:

            package_version = (
                fetch_package_version(
                    library
                )
            )

            if package_version is None:

                print(
                    f"❌ {library:<24} : "
                    f"NOT INSTALLED"
                )

            elif package_version == "UNKNOWN":

                print(
                    f"⚠️ {library:<24} : "
                    f"VERSION UNKNOWN"
                )

            else:

                print(
                    f"✅ {library:<24} : "
                    f"{package_version}"
                )

        except Exception as error:

            print(
                f"⚠️ {library:<24} : "
                f"ERROR ({error})"
            )

    # =========================================================
    # CUDA VALIDATION
    # =========================================================

    print("\n=================================================")
    print(" CUDA & GPU VALIDATION ")
    print("=================================================\n")

    try:

        import torch

        print(
            f"🔥 PyTorch Version : "
            f"{torch.__version__}"
        )

        if torch.cuda.is_available():

            print(
                f"⚡ CUDA Available  : YES"
            )

            print(
                f"⚡ CUDA Version    : "
                f"{torch.version.cuda}"
            )

            print(
                f"🖥️ GPU Device      : "
                f"{torch.cuda.get_device_name(0)}"
            )

            print(
                f"📦 GPU Count       : "
                f"{torch.cuda.device_count()}"
            )

            total_memory_gb = (

                torch.cuda.get_device_properties(0)
                .total_memory

                / (1024 ** 3)
            )

            print(
                f"💾 GPU Memory      : "
                f"{total_memory_gb:.2f} GB"
            )

        else:

            print(
                "⚠️ CUDA Available  : NO"
            )

            print(
                "Running in CPU-only mode."
            )

    except ImportError:

        print(
            "❌ PyTorch not installed."
        )

    except Exception as error:

        print(
            f"⚠️ CUDA validation failed.\n"
            f"Reason: {error}"
        )

    # =========================================================
    # FINAL STATUS
    # =========================================================

    print("\n=================================================")
    print(" SkyLens AI - Validation Complete ")
    print("=================================================\n")

# =============================================================
# ENTRY POINT
# =============================================================

if __name__ == "__main__":

    validate_environment()
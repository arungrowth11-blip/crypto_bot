#!/usr/bin/env python3
"""
Kronos Models Final Downloader
Downloads all Kronos model files directly into your models/ folder
"""

import os
import sys
import datetime

# Ensure huggingface_hub is installed
try:
    from huggingface_hub import snapshot_download
except ImportError:
    print("Installing huggingface_hub...")
    os.system(f"{sys.executable} -m pip install huggingface_hub")
    from huggingface_hub import snapshot_download

# =============================================================
# CONFIGURATION
# =============================================================
BASE_DIR = os.path.join(os.path.expanduser("~"), "Desktop", "crypto_bot")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

print("=" * 60)
print("🔧 Kronos Models Final Downloader")
print("=" * 60)
print(f"📁 Models Directory: {MODELS_DIR}")
print("")

# =============================================================
# MODEL LIST (CORRECT REPOS)
# =============================================================
models = [
    {
        "name": "Kronos-mini",
        "repo": "NeoQuasar/Kronos-mini",
        "folder": "Kronos-mini",
        "description": "Lightweight time series model (4.1M params)"
    },
    {
        "name": "Kronos-small",
        "repo": "NeoQuasar/Kronos-small",
        "folder": "Kronos-small",
        "description": "Balanced time series model (24.7M params)"
    },
    {
        "name": "Kronos-base",
        "repo": "NeoQuasar/Kronos-base",
        "folder": "Kronos-base",
        "description": "Larger time series model (102.3M params, optional)"
    },
    {
        "name": "Kronos-Tokenizer-2k",
        "repo": "NeoQuasar/Kronos-Tokenizer-2k",
        "folder": "Kronos-Tokenizer-2k",
        "description": "Tokenizer for Kronos-mini (2k context)"
    },
    {
        "name": "Kronos-Tokenizer-base",
        "repo": "NeoQuasar/Kronos-Tokenizer-base",
        "folder": "Kronos-Tokenizer-base",
        "description": "Tokenizer for Kronos-small/base (512 context)"
    }
]

# =============================================================
# DOWNLOAD FUNCTION
# =============================================================
def download_model(repo_id, local_dir):
    """Download entire model repo to local_dir using snapshot_download."""
    print(f"\n📥 Downloading {repo_id} ...")
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            local_dir_use_symlinks=False,
            resume_download=True,
            ignore_patterns=["*.safetensors.index.json"]
        )
        print(f"   ✅ Downloaded to: {local_dir}")
        return True
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False

# =============================================================
# MAIN EXECUTION
# =============================================================
print("🔍 Checking for existing downloads...")
success = []
failed = []

for model in models:
    target_dir = os.path.join(MODELS_DIR, model["folder"])
    if os.path.exists(target_dir) and any(os.listdir(target_dir)):
        print(f"\n✅ {model['name']} already exists in {target_dir}, skipping download.")
        success.append(model["name"])
        continue

    print("-" * 50)
    print(f"📦 {model['name']}")
    print(f"   📝 {model['description']}")
    print("-" * 50)

    if download_model(model["repo"], target_dir):
        success.append(model["name"])
    else:
        failed.append(model["name"])

# =============================================================
# CREATE CONFIG FILE FOR BOT
# =============================================================
config_content = f'''# Kronos models configuration
# Generated on {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

KRONOS_MINI_PATH = r"{os.path.join(MODELS_DIR, 'Kronos-mini')}"
KRONOS_SMALL_PATH = r"{os.path.join(MODELS_DIR, 'Kronos-small')}"
KRONOS_BASE_PATH = r"{os.path.join(MODELS_DIR, 'Kronos-base')}"
KRONOS_TOKENIZER_2K_PATH = r"{os.path.join(MODELS_DIR, 'Kronos-Tokenizer-2k')}"
KRONOS_TOKENIZER_BASE_PATH = r"{os.path.join(MODELS_DIR, 'Kronos-Tokenizer-base')}"
'''

config_path = os.path.join(MODELS_DIR, "kronos_paths.py")
with open(config_path, "w") as f:
    f.write(config_content)

print("\n" + "=" * 60)
print("📊 DOWNLOAD SUMMARY")
print("=" * 60)

if success:
    print("\n✅ Successfully downloaded:")
    for name in success:
        print(f"   • {name}")

if failed:
    print("\n❌ Failed downloads:")
    for name in failed:
        print(f"   • {name}")

print(f"\n📁 All models saved to: {MODELS_DIR}")
print(f"📋 Path config saved to: {config_path}")

print("\n" + "=" * 60)
print("🚀 NEXT STEPS")
print("=" * 60)
print("""
1. ✅ Kronos models are now in your models/ folder.

2. To use them in your Power Crypto Bot, you need to load them with
   'trust_remote_code=True' because they are custom models.

   In your bot code, find where models are loaded (probably in MLEnsemble class)
   and replace the loading code with:

   from transformers import AutoModel, AutoTokenizer
   import torch

   # Example for Kronos-mini
   model_path = os.path.join(config.MODELS_DIR, "Kronos-mini")
   tokenizer_path = os.path.join(config.MODELS_DIR, "Kronos-Tokenizer-2k")

   model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
   tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

3. Alternatively, you can use the paths from the generated config file:
   from models.kronos_paths import KRONOS_MINI_PATH

4. Run your bot and check /health – you should see ✅ for ML model now.

5. Note: These models require PyTorch and transformers. They are designed for
   time series forecasting; you may need to adapt your bot's code to use them.
""")
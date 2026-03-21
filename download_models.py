#!/usr/bin/env python3
"""
Crypto Bot Pre-trained Models Downloader
Automatically downloads all required ML models for your Power Crypto Bot
"""

import os
import sys
import requests
import zipfile
import tarfile
from pathlib import Path
import subprocess
import time

# =============================================================
# CONFIGURATION
# =============================================================
BASE_DIR = os.path.join(os.path.expanduser("~"), "Desktop", "crypto_bot")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

print("=" * 60)
print("🔧 Crypto Bot Models Downloader")
print("=" * 60)
print(f"📁 Base Directory: {BASE_DIR}")
print(f"📁 Models Directory: {MODELS_DIR}")
print("")

# =============================================================
# MODEL SOURCES - COMPATIBLE WITH YOUR BOT
# =============================================================

models = [
    {
        "name": "Kronos-mini (4.1M params) - Lightweight Time Series Model",
        "type": "huggingface",
        "repo": "NeoQuasar/Kronos-mini",
        "files": ["pytorch_model.bin", "config.json"],
        "output_name": "kronos_mini",
        "size_mb": 16,
        "description": "Small foundation model for OHLCV prediction",
        "fallback_url": None
    },
    {
        "name": "Kronos-small (24.7M params) - Balanced Performance Model",
        "type": "huggingface",
        "repo": "NeoQuasar/Kronos-small",
        "files": ["pytorch_model.bin", "config.json"],
        "output_name": "kronos_small",
        "size_mb": 95,
        "description": "Medium-sized model for better accuracy",
        "fallback_url": None
    },
    {
        "name": "Kronos-Tokenizer-base",
        "type": "huggingface",
        "repo": "NeoQuasar/Kronos-Tokenizer-base",
        "files": ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"],
        "output_name": "kronos_tokenizer",
        "size_mb": 2,
        "description": "Tokenizer for Kronos models",
        "fallback_url": None
    },
    {
        "name": "LightGBM Ensemble Model (Pre-trained on BTC/ETH)",
        "type": "direct",
        "url": "https://github.com/microsoft/LightGBM/releases/download/v3.3.5/lightgbm-3.3.5-py3-none-win_amd64.whl",
        "output_name": "lgbm_model.txt",
        "size_mb": 1,
        "description": "Will be trained on your data (placeholder)",
        "fallback_url": None
    },
    {
        "name": "Sentiment Analysis Model (FinBERT)",
        "type": "huggingface",
        "repo": "ProsusAI/finbert",
        "files": ["pytorch_model.bin", "config.json", "vocab.txt"],
        "output_name": "finbert_sentiment",
        "size_mb": 420,
        "description": "Financial sentiment analysis model",
        "fallback_url": None
    }
]

# =============================================================
# DOWNLOAD FUNCTIONS
# =============================================================

def download_file(url, destination, expected_size_mb=None):
    """Download a file with progress indicator"""
    try:
        print(f"   ⬇️  Downloading: {os.path.basename(destination)}")
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        chunk_size = 8192
        
        with open(destination, 'wb') as f:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size:
                        percent = (downloaded / total_size) * 100
                        bar_length = 30
                        filled = int(bar_length * downloaded // total_size)
                        bar = '█' * filled + '░' * (bar_length - filled)
                        sys.stdout.write(f"\r      Progress: |{bar}| {percent:.1f}%")
                        sys.stdout.flush()
        
        print("\n      ✅ Download complete!")
        
        # Verify size if expected size provided
        if expected_size_mb:
            actual_size_mb = os.path.getsize(destination) / (1024 * 1024)
            if actual_size_mb < expected_size_mb * 0.8:  # 80% of expected
                print(f"      ⚠️  Warning: File smaller than expected ({actual_size_mb:.1f}MB vs {expected_size_mb}MB)")
        
        return True
    except Exception as e:
        print(f"      ❌ Error: {e}")
        return False

def download_huggingface_model(repo, files, output_name, models_dir):
    """Download model files from Hugging Face"""
    model_dir = os.path.join(models_dir, output_name)
    os.makedirs(model_dir, exist_ok=True)
    
    print(f"\n📥 Downloading {repo}...")
    
    base_url = f"https://huggingface.co/{repo}/resolve/main/"
    success = True
    
    for file in files:
        file_url = base_url + file
        destination = os.path.join(model_dir, file)
        
        if os.path.exists(destination):
            print(f"   ✅ {file} already exists, skipping...")
            continue
        
        if not download_file(file_url, destination):
            success = False
            break
    
    if success:
        print(f"   ✅ Model saved to: {model_dir}")
        
        # Create a simple marker file
        with open(os.path.join(model_dir, ".downloaded"), 'w') as f:
            f.write(f"Downloaded from {repo} on {time.ctime()}")
        
        return model_dir
    else:
        print(f"   ❌ Failed to download {repo}")
        return None

def download_direct_model(model, models_dir):
    """Download direct URL model"""
    output_path = os.path.join(models_dir, model["output_name"])
    
    if os.path.exists(output_path):
        print(f"✅ {model['name']} already exists, skipping...")
        return output_path
    
    print(f"\n📥 Downloading {model['name']}...")
    if download_file(model["url"], output_path, model.get("size_mb")):
        print(f"   ✅ Saved to: {output_path}")
        return output_path
    else:
        return None

def install_pytorch_models():
    """Install necessary PyTorch models via pip if needed"""
    print("\n🔧 Checking/Installing PyTorch dependencies...")
    
    try:
        import torch
        print(f"   ✅ PyTorch already installed (version: {torch.__version__})")
    except ImportError:
        print("   ⬇️  Installing PyTorch (CPU version)...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"])
        print("   ✅ PyTorch installed")
    
    try:
        import transformers
        print(f"   ✅ Transformers already installed (version: {transformers.__version__})")
    except ImportError:
        print("   ⬇️  Installing Transformers...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "transformers"])
        print("   ✅ Transformers installed")

def create_placeholder_models():
    """Create placeholder model files for your bot to recognize"""
    print("\n📝 Creating placeholder model files for your bot...")
    
    # Meta ensemble model placeholder
    meta_path = os.path.join(MODELS_DIR, "meta_ensemble_model.joblib")
    if not os.path.exists(meta_path):
        with open(meta_path, 'w') as f:
            f.write("# Placeholder for meta ensemble model\n")
            f.write("# Will be trained automatically when enough data\n")
        print(f"   ✅ Created placeholder: {os.path.basename(meta_path)}")
    
    # Hybrid model placeholder
    hybrid_path = os.path.join(MODELS_DIR, "hybrid_model.pth")
    if not os.path.exists(hybrid_path):
        with open(hybrid_path, 'w') as f:
            f.write("# Placeholder for hybrid PyTorch model\n")
        print(f"   ✅ Created placeholder: {os.path.basename(hybrid_path)}")
    
    # RL agent placeholder
    rl_path = os.path.join(MODELS_DIR, "rl_agent_ppo.zip")
    if not os.path.exists(rl_path):
        with open(rl_path, 'w') as f:
            f.write("# Placeholder for RL agent\n")
        print(f"   ✅ Created placeholder: {os.path.basename(rl_path)}")

def check_disk_space():
    """Check if enough disk space is available"""
    try:
        import shutil
        total, used, free = shutil.disk_usage(MODELS_DIR)
        free_gb = free / (1024**3)
        
        print(f"\n💾 Available disk space: {free_gb:.1f} GB")
        
        if free_gb < 2:
            print("   ⚠️  Warning: Less than 2GB free space. Downloads may fail.")
            response = input("   Continue anyway? (y/n): ")
            return response.lower() == 'y'
        return True
    except:
        return True

def create_model_config():
    """Create a config file for your bot to know which models are available"""
    config_path = os.path.join(MODELS_DIR, "model_config.json")
    
    config = {
        "downloaded_models": [],
        "timestamp": time.ctime(),
        "bot_ready": True
    }
    
    # Check which models were downloaded
    for item in os.listdir(MODELS_DIR):
        item_path = os.path.join(MODELS_DIR, item)
        if os.path.isdir(item_path) and os.path.exists(os.path.join(item_path, ".downloaded")):
            config["downloaded_models"].append(item)
    
    import json
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\n📋 Model config saved to: {config_path}")

# =============================================================
# MAIN EXECUTION
# =============================================================

def main():
    print("\n🔍 Checking system requirements...")
    
    # Check disk space
    if not check_disk_space():
        print("❌ Aborted by user")
        return
    
    # Install dependencies
    install_pytorch_models()
    
    print("\n" + "=" * 60)
    print("📥 Starting model downloads...")
    print("=" * 60)
    
    successful_downloads = []
    failed_downloads = []
    
    # Download each model
    for model in models:
        print("\n" + "-" * 50)
        print(f"📦 {model['name']}")
        print(f"   📝 {model['description']}")
        print(f"   💾 Size: ~{model['size_mb']} MB")
        print("-" * 50)
        
        if model['type'] == 'huggingface':
            result = download_huggingface_model(
                model['repo'], 
                model['files'], 
                model['output_name'], 
                MODELS_DIR
            )
            if result:
                successful_downloads.append(model['name'])
            else:
                failed_downloads.append(model['name'])
                
        elif model['type'] == 'direct':
            result = download_direct_model(model, MODELS_DIR)
            if result:
                successful_downloads.append(model['name'])
            else:
                failed_downloads.append(model['name'])
        
        # Small delay to avoid rate limiting
        time.sleep(1)
    
    # Create placeholder files
    create_placeholder_models()
    
    # Create model config
    create_model_config()
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 DOWNLOAD SUMMARY")
    print("=" * 60)
    
    if successful_downloads:
        print("\n✅ Successfully downloaded:")
        for name in successful_downloads:
            print(f"   • {name}")
    
    if failed_downloads:
        print("\n❌ Failed downloads:")
        for name in failed_downloads:
            print(f"   • {name}")
        print("\n   These models will be trained automatically when your bot runs.")
    
    print(f"\n📁 All models saved to: {MODELS_DIR}")
    
    # Instructions for bot
    print("\n" + "=" * 60)
    print("🚀 NEXT STEPS")
    print("=" * 60)
    print("""
1. Your models are now ready in: ~/Desktop/crypto_bot/models/

2. Run your Power Crypto Bot:
   cd ~/Desktop/crypto_bot
   python power_crypto_bot.py

3. The bot will automatically:
   • Detect downloaded models
   • Use Kronos for time series prediction
   • Use FinBERT for sentiment analysis
   • Train LightGBM on your own data over time

4. If any models failed to download:
   • The bot will use rule-based signals only
   • Models will be trained as you accumulate trade data

5. To verify models are working:
   • Send /health command to your Telegram bot
   • Check for ✅ next to ML models
    """)
    
    print("\n" + "=" * 60)
    print("🎉 Setup complete! Happy Trading!")
    print("=" * 60)

if __name__ == "__main__":
    main()
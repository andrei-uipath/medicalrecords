"""
Setup script for Medical Records RAG System.
Handles installation, configuration, and initial setup.
"""

import os
import sys
import subprocess
import platform
from pathlib import Path


def print_header():
    """Print setup header."""
    print("=" * 60)
    print("🏥 Medical Records RAG System Setup")
    print("   Offline AI-powered medical records management")
    print("=" * 60)


def check_python_version():
    """Check if Python version is compatible."""
    print("\n📋 Checking Python version...")
    version = sys.version_info
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        print(f"   Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True


def create_virtual_environment():
    """Create a Python virtual environment."""
    print("\n🐍 Creating Python virtual environment...")
    
    # Check if venv already exists
    if os.path.exists("venv"):
        print("⚠️  Virtual environment already exists. Skipping creation.")
        return True
    
    try:
        # Create virtual environment
        subprocess.check_call([sys.executable, "-m", "venv", "venv"])
        print("✅ Virtual environment created successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to create virtual environment: {e}")
        return False


def get_python_executable():
    """Get the Python executable path in the virtual environment."""
    if platform.system() == "Windows":
        return os.path.join("venv", "Scripts", "python.exe")
    else:
        return os.path.join("venv", "bin", "python")


def get_activation_command():
    """Get the command to activate the virtual environment based on OS."""
    if platform.system() == "Windows":
        return ".\\venv\\Scripts\\Activate.ps1"
    else:
        return "source venv/bin/activate"


def install_dependencies():
    """Install Python dependencies in the virtual environment."""
    print("\n📦 Installing Python dependencies...")
    
    python_exe = get_python_executable()
    
    if not os.path.exists(python_exe):
        print("❌ Virtual environment Python not found. Please create venv first.")
        return False
    
    try:
        # Upgrade pip first
        print("  📈 Upgrading pip in virtual environment...")
        subprocess.check_call([python_exe, "-m", "pip", "install", "--upgrade", "pip"])
        
        # Install requirements
        print("  📋 Installing from requirements.txt...")
        subprocess.check_call([python_exe, "-m", "pip", "install", "-r", "requirements.txt"])
        
        print("✅ Dependencies installed successfully in virtual environment")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False


def setup_directories():
    """Create necessary directories."""
    print("\n📁 Setting up directories...")
    
    directories = [
        "./data",
        "./data/documents", 
        "./data/vector_db",
        "./config",
        "./logs"
    ]
    
    for directory in directories:
        try:
            os.makedirs(directory, exist_ok=True)
            print(f"✅ Created: {directory}")
        except Exception as e:
            print(f"❌ Failed to create {directory}: {e}")
            return False
    
    return True


def create_environment_file():
    """Create .env file if it doesn't exist."""
    print("\n⚙️  Setting up environment configuration...")
    
    env_file = ".env"
    env_example = ".env.example"
    
    if os.path.exists(env_file):
        print(f"✅ {env_file} already exists")
        return True
    
    if os.path.exists(env_example):
        try:
            # Copy .env.example to .env
            with open(env_example, 'r') as src:
                content = src.read()
            
            with open(env_file, 'w') as dst:
                dst.write(content)
            
            print(f"✅ Created {env_file} from {env_example}")
            return True
            
        except Exception as e:
            print(f"❌ Failed to create {env_file}: {e}")
            return False
    else:
        # Create basic .env file
        env_content = """# Medical Records System Environment Variables

# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2

# Data Directories
DATA_DIR=./data
DOCUMENTS_DIR=./data/documents/testDocs
VECTOR_DB_DIR=./data/vector_db

# Logging
LOG_LEVEL=INFO
LOG_FILE=./logs/medical_rag.log

# Privacy Settings
ENCRYPT_DOCUMENTS=false
ANONYMIZE_LOGS=true
"""
        
        try:
            with open(env_file, 'w') as f:
                f.write(env_content)
            
            print(f"✅ Created basic {env_file}")
            return True
            
        except Exception as e:
            print(f"❌ Failed to create {env_file}: {e}")
            return False


def download_nltk_data():
    """Download required NLTK data using virtual environment Python."""
    print("\n[SETUP] Downloading NLTK data...")
    
    python_exe = get_python_executable()
    
    if not os.path.exists(python_exe):
        print("[ERROR] Virtual environment Python not found.")
        return False
    
    try:
        # Download NLTK data using virtual environment Python
        nltk_script = '''
import nltk
try:
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    print("[SUCCESS] NLTK data downloaded successfully")
except Exception as e:
    print(f"[ERROR] Failed to download NLTK data: {e}")
    exit(1)
'''
        
        result = subprocess.run([python_exe, "-c", nltk_script], 
                              capture_output=True, text=True, encoding='utf-8')
        
        if result.returncode == 0:
            print("[SUCCESS] NLTK data downloaded")
            return True
        else:
            print(f"[ERROR] Failed to download NLTK data: {result.stderr}")
            return False
        
    except Exception as e:
        print(f"[ERROR] Failed to download NLTK data: {e}")
        return False


def check_ollama_installation():
    """Check if Ollama is installed and provide instructions."""
    print("\n🤖 Checking Ollama installation...")
    
    # Check if ollama command is available
    try:
        result = subprocess.run(["ollama", "--version"], 
                              capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            print("✅ Ollama is installed")
            print(f"   Version: {result.stdout.strip()}")
            
            # Check if service is running
            try:
                import requests
                response = requests.get("http://localhost:11434/api/tags", timeout=5)
                if response.status_code == 200:
                    print("✅ Ollama service is running")
                    
                    # Check for available models
                    data = response.json()
                    models = [model["name"] for model in data.get("models", [])]
                    
                    if models:
                        print(f"✅ Available models: {', '.join(models)}")
                    else:
                        print("⚠️  No models installed")
                        print("   Run: ollama pull llama2")
                    
                else:
                    print("⚠️  Ollama service not responding")
                    
            except Exception:
                print("⚠️  Ollama service not running")
                print("   Start with: ollama serve")
            
            return True
            
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Ollama not found")
        print("\n📥 Ollama Installation Instructions:")
        
        system = platform.system().lower()
        
        if system == "windows":
            print("   1. Download from: https://ollama.ai/download/windows")
            print("   2. Run the installer")
            print("   3. Restart your terminal")
            print("   4. Run: ollama pull llama2")
        elif system == "darwin":  # macOS
            print("   1. Download from: https://ollama.ai/download/mac")
            print("   2. Run the installer")
            print("   3. Run: ollama pull llama2")
        else:  # Linux
            print("   1. Run: curl -fsSL https://ollama.ai/install.sh | sh")
            print("   2. Run: ollama pull llama2")
        
        return False


def create_run_scripts():
    """Create convenient run scripts that use the virtual environment."""
    print("\n📝 Creating run scripts...")
    
    try:
        if platform.system() == "Windows":
            # Windows batch file
            batch_content = """@echo off
echo Activating virtual environment...
call venv\\Scripts\\activate.bat
echo Starting Medical Records RAG System...
set PYTHONIOENCODING=utf-8
python src\\cli.py %*
"""
            with open("run.bat", 'w') as f:
                f.write(batch_content)
            
            # PowerShell script
            ps_content = """# Medical Records RAG System - PowerShell Runner
Write-Host "Activating virtual environment..." -ForegroundColor Green
& .\\venv\\Scripts\\Activate.ps1
Write-Host "Starting Medical Records RAG System..." -ForegroundColor Green
$env:PYTHONIOENCODING="utf-8"
python src\\cli.py $args
"""
            with open("run.ps1", 'w') as f:
                f.write(ps_content)
            
            print("✅ Created run.bat and run.ps1")
        
        else:
            # Unix shell script
            shell_content = """#!/bin/bash
echo "Activating virtual environment..."
source venv/bin/activate
echo "Starting Medical Records RAG System..."
python src/cli.py "$@"
"""
            with open("run.sh", 'w') as f:
                f.write(shell_content)
            
            # Make executable
            os.chmod("run.sh", 0o755)
            print("✅ Created run.sh")
        
        return True
        
    except Exception as e:
        print(f"❌ Failed to create run scripts: {e}")
        return False


def run_initial_test():
    """Run a basic test to verify installation using virtual environment."""
    print("\n[TEST] Running system test...")
    
    python_exe = get_python_executable()
    
    if not os.path.exists(python_exe):
        print("[ERROR] Virtual environment Python not found.")
        return False
    
    try:
        # Test imports using virtual environment Python
        test_script = '''
import sys
sys.path.insert(0, "./src")

try:
    from ollama_client import check_ollama_setup
    from rag_system import create_rag_system
    print("[SUCCESS] Core modules imported successfully")
    
    # Test Ollama connection
    ollama_status = check_ollama_setup()
    if ollama_status["ollama_running"]:
        print("[SUCCESS] Ollama connectivity test passed")
    else:
        print("[WARNING] Ollama not running (this is OK for now)")
    
    # Test RAG system initialization
    rag_system = create_rag_system()
    print("[SUCCESS] RAG system initialization test passed")
    
except Exception as e:
    print(f"[ERROR] System test failed: {e}")
    exit(1)
'''
        
        result = subprocess.run([python_exe, "-c", test_script], 
                              capture_output=True, text=True, encoding='utf-8')
        
        if result.returncode == 0:
            print(result.stdout)
            return True
        else:
            print(f"[ERROR] System test failed: {result.stderr}")
            return False
        
    except Exception as e:
        print(f"[ERROR] System test failed: {e}")
        return False


def print_next_steps():
    """Print next steps for the user."""
    print("\n" + "=" * 60)
    print("🎉 Setup Complete!")
    print("=" * 60)
    
    print("\n📋 Next Steps:")
    print("1. Make sure Ollama is running:")
    print("   - Download from: https://ollama.ai/")
    print("   - Install a model: ollama pull llama2")
    print("   - Start service: ollama serve")
    
    activation_cmd = get_activation_command()
    
    print("\n2. Activate the virtual environment:")
    if platform.system() == "Windows":
        print(f"   PowerShell: {activation_cmd}")
        print("   CMD: .\\venv\\Scripts\\activate.bat")
    else:
        print(f"   {activation_cmd}")
    
    print("\n3. OR use the convenient run scripts:")
    if platform.system() == "Windows":
        print("   .\\run.ps1 setup")
        print("   .\\run.bat setup")
    else:
        print("   ./run.sh setup")
    
    print("\n4. Verify setup:")
    if platform.system() == "Windows":
        print("   .\\run.ps1 setup")
    else:
        print("   ./run.sh setup")
    
    print("\n5. Add your first medical document:")
    if platform.system() == "Windows":
        print('   .\\run.ps1 add-document "medical_record.pdf" --patient "Patient Name"')
    else:
        print('   ./run.sh add-document "medical_record.pdf" --patient "Patient Name"')
    
    print("\n6. Query your records:")
    if platform.system() == "Windows":
        print('   .\\run.ps1 query "When did my child last have the flu?"')
    else:
        print('   ./run.sh query "When did my child last have the flu?"')
    
    print("\n7. Start interactive mode:")
    if platform.system() == "Windows":
        print("   .\\run.ps1 interactive")
    else:
        print("   ./run.sh interactive")
    
    print("\n📚 Documentation:")
    print("   - README.md - Full documentation")
    print("   - QUICKSTART.md - Quick start guide")
    print("   - TROUBLESHOOTING.md - Help & solutions")
    print("   - config/config.yaml - Configuration options")
    
    print("\n🔒 Privacy Note:")
    print("   All data stays on your computer. No external API calls are made.")
    print("   Virtual environment ensures clean dependency isolation.")


def main():
    """Main setup function."""
    print_header()
    
    success = True
    
    # Check Python version
    if not check_python_version():
        success = False
    
    # Create virtual environment
    if success and not create_virtual_environment():
        success = False
    
    # Install dependencies in virtual environment
    if success and not install_dependencies():
        success = False
    
    # Setup directories
    if success and not setup_directories():
        success = False
    
    # Create environment file
    if success and not create_environment_file():
        success = False
    
    # Download NLTK data
    if success and not download_nltk_data():
        success = False
    
    # Check Ollama (not required for setup success)
    check_ollama_installation()
    
    # Create run scripts
    if success and not create_run_scripts():
        success = False
    
    # Run tests
    if success and not run_initial_test():
        success = False
    
    # Print results
    if success:
        print_next_steps()
    else:
        print("\n❌ Setup encountered errors. Please check the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
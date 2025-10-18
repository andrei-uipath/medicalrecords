#!/usr/bin/env python3
"""
Simple test script for Medical Records RAG System
Tests basic functionality without Unicode characters
"""

import sys
import os
import subprocess
import platform

def test_virtual_environment():
    """Test if virtual environment exists and works."""
    print("[TEST] Checking virtual environment...")
    
    if platform.system() == "Windows":
        python_exe = os.path.join("venv", "Scripts", "python.exe")
    else:
        python_exe = os.path.join("venv", "bin", "python")
    
    if not os.path.exists(python_exe):
        print("[ERROR] Virtual environment not found. Run 'python setup.py' first.")
        return False
    
    try:
        result = subprocess.run([python_exe, "--version"], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print(f"[SUCCESS] Virtual environment Python: {result.stdout.strip()}")
            return True
        else:
            print("[ERROR] Virtual environment Python not working")
            return False
    except Exception as e:
        print(f"[ERROR] Virtual environment test failed: {e}")
        return False

def test_dependencies():
    """Test if required dependencies are installed."""
    print("[TEST] Checking dependencies...")
    
    if platform.system() == "Windows":
        python_exe = os.path.join("venv", "Scripts", "python.exe")
    else:
        python_exe = os.path.join("venv", "bin", "python")
    
    required_packages = [
        "chromadb", "sentence_transformers", "ollama", 
        "PyPDF2", "python-docx", "rich", "click"
    ]
    
    for package in required_packages:
        try:
            # Handle special package name mappings
            import_name = package
            if package == "python-docx":
                import_name = "docx"
            elif package == "PyPDF2":
                import_name = "PyPDF2"
            else:
                import_name = package.replace("-", "_")
            
            test_script = f"import {import_name}"
            result = subprocess.run([python_exe, "-c", test_script], 
                                  capture_output=True, text=True, timeout=10)
            
            if result.returncode == 0:
                print(f"[SUCCESS] {package}")
            else:
                print(f"[ERROR] {package} - not installed")
                return False
        except Exception as e:
            print(f"[ERROR] {package} - test failed: {e}")
            return False
    
    return True

def test_ollama():
    """Test Ollama installation and connectivity."""
    print("[TEST] Checking Ollama...")
    
    try:
        result = subprocess.run(["ollama", "--version"], 
                              capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            print(f"[SUCCESS] Ollama installed: {result.stdout.strip()}")
            
            # Test if service is running
            try:
                import requests
                response = requests.get("http://localhost:11434/api/tags", timeout=5)
                if response.status_code == 200:
                    print("[SUCCESS] Ollama service is running")
                    
                    data = response.json()
                    models = [model["name"] for model in data.get("models", [])]
                    if models:
                        print(f"[SUCCESS] Available models: {', '.join(models)}")
                    else:
                        print("[WARNING] No models installed. Run: ollama pull llama2")
                else:
                    print("[WARNING] Ollama service not responding")
            except Exception:
                print("[WARNING] Ollama service not running. Run: ollama serve")
            
            return True
        else:
            print("[ERROR] Ollama not installed")
            return False
            
    except Exception as e:
        print(f"[ERROR] Ollama check failed: {e}")
        return False

def test_core_modules():
    """Test if core modules can be imported."""
    print("[TEST] Testing core modules...")
    
    if platform.system() == "Windows":
        python_exe = os.path.join("venv", "Scripts", "python.exe")
    else:
        python_exe = os.path.join("venv", "bin", "python")
    
    test_script = '''
import sys
sys.path.insert(0, "./src")

try:
    from ollama_client import create_ollama_client
    from rag_system import create_rag_system
    from document_processor import create_document_processor
    from query_interface import create_medical_query_interface
    print("[SUCCESS] All core modules imported successfully")
except Exception as e:
    print(f"[ERROR] Module import failed: {e}")
    exit(1)
'''
    
    try:
        result = subprocess.run([python_exe, "-c", test_script], 
                              capture_output=True, text=True, timeout=30)
        
        if result.returncode == 0:
            print(result.stdout.strip())
            return True
        else:
            print(f"[ERROR] Core modules test failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"[ERROR] Core modules test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("=" * 50)
    print("Medical Records RAG System - Test Suite")
    print("=" * 50)
    
    tests = [
        ("Virtual Environment", test_virtual_environment),
        ("Dependencies", test_dependencies),
        ("Ollama", test_ollama),
        ("Core Modules", test_core_modules)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n[{test_name.upper()}]")
        if test_func():
            passed += 1
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed}/{total} passed")
    
    if passed == total:
        print("[SUCCESS] All tests passed! System is ready to use.")
        print("\nNext steps:")
        if platform.system() == "Windows":
            print("1. .\\run.ps1 add-document \"medical_record.pdf\" --patient \"Patient Name\"")
            print("2. .\\run.ps1 query \"Your medical question\"")
            print("3. .\\run.ps1 interactive")
        else:
            print("1. ./run.sh add-document \"medical_record.pdf\" --patient \"Patient Name\"")
            print("2. ./run.sh query \"Your medical question\"")
            print("3. ./run.sh interactive")
    else:
        print("[WARNING] Some tests failed. Please check the output above.")
        if passed < 2:
            print("Run 'python setup.py' to fix basic setup issues.")

if __name__ == "__main__":
    main()
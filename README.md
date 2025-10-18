# Medical Records Management System

A privacy-first, offline medical records management system using Ollama and RAG (Retrieval-Augmented Generation) for storing and querying family medical records.

## Features

- **100% Offline**: Uses Ollama for local AI processing - no data leaves your machine
- **RAG System**: Vector database for intelligent document search and retrieval
- **Medical NLP**: Specialized parsing for medical documents and terminology
- **Natural Language Queries**: Ask questions like "When did my child last have the flu?"
- **Privacy-First**: All data stored locally with no external API calls
- **Multi-format Support**: PDF, DOCX, TXT medical records

## Quick Start

1. **Install Ollama**:
   ```bash
   # Download from https://ollama.ai/
   ollama pull llama2  # or your preferred model
   ```

2. **Setup the System** (creates virtual environment and installs dependencies):
   ```bash
   python setup.py
   ```

3. **Activate Virtual Environment**:
   ```bash
   # Windows PowerShell
   .\venv\Scripts\Activate.ps1
   
   # Windows CMD
   venv\Scripts\activate.bat
   
   # Linux/Mac
   source venv/bin/activate
   ```

4. **Add Medical Records** (using run scripts):
   ```bash
   # Windows
   .\run.ps1 add-document "medical_record.pdf" --patient "Child Name"
   
   # Linux/Mac
   ./run.sh add-document "medical_record.pdf" --patient "Child Name"
   ```

5. **Query Your Records**:
   ```bash
   # Windows  
   .\run.ps1 query "When did my child last have the flu?"
   
   # Linux/Mac
   ./run.sh query "When did my child last have the flu?"
   ```

## Directory Structure

```
documentSorter/
├── src/                    # Source code
├── data/                   # Data storage
│   ├── documents/          # Original documents
│   └── vector_db/          # ChromaDB storage
├── config/                 # Configuration files
└── requirements.txt        # Dependencies
```

## Privacy & Security

- All processing happens locally using Ollama
- No external API calls or data transmission
- Documents stored encrypted locally
- Vector embeddings computed offline

## Supported Document Types

- PDF medical records
- Word documents
- Text files
- Lab reports
- Prescription records
- Visit summaries
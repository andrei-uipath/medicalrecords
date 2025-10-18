# Medical Records RAG System - Quick Start Guide

## 🚀 Quick Installation

1. **Install Ollama**:
   - Download from [https://ollama.ai/](https://ollama.ai/)
   - Install and start the service
   - Pull a model: `ollama pull llama2`

2. **Setup the system** (creates virtual environment):
   ```bash
   python setup.py
   ```

3. **Verify installation**:
   ```bash
   # Windows
   .\run.ps1 setup
   
   # Linux/Mac
   ./run.sh setup
   ```

## 📄 Adding Medical Records

Add your first document:
```bash
# Windows
.\run.ps1 add-document "medical_record.pdf" --patient "John Doe" --type "visit_summary"

# Linux/Mac  
./run.sh add-document "medical_record.pdf" --patient "John Doe" --type "visit_summary"
```

Supported formats: PDF, DOCX, TXT

## 🔍 Querying Records

Ask natural language questions:
```bash
# Windows
.\run.ps1 query "When did John last have the flu?"
.\run.ps1 query "What medications is my daughter currently taking?"
.\run.ps1 query "Show me all visits for chest pain" --patient "Jane Doe"

# Linux/Mac
./run.sh query "When did John last have the flu?"
./run.sh query "What medications is my daughter currently taking?" 
./run.sh query "Show me all visits for chest pain" --patient "Jane Doe"
```

## 🖥️ Interactive Mode

Start interactive querying:
```bash
# Windows
.\run.ps1 interactive

# Linux/Mac
./run.sh interactive
```

## 📊 System Management

### List all patients:
```bash
# Windows: .\run.ps1 list-patients
# Linux/Mac: ./run.sh list-patients
```

### Get patient summary:
```bash
# Windows: .\run.ps1 patient-summary "John Doe"
# Linux/Mac: ./run.sh patient-summary "John Doe"
```

### View medical timeline:
```bash
# Windows: .\run.ps1 timeline "John Doe"
# Linux/Mac: ./run.sh timeline "John Doe"
```

### System statistics:
```bash
# Windows: .\run.ps1 stats
# Linux/Mac: ./run.sh stats
```

### Create backup:
```bash
# Windows: .\run.ps1 backup --backup-path "my_medical_backup.json"
# Linux/Mac: ./run.sh backup --backup-path "my_medical_backup.json"
```

## 🔧 Configuration

Edit `config/config.yaml` to customize:
- Ollama model and settings
- Vector database parameters
- Document processing options

## 🔒 Privacy Features

- ✅ 100% offline processing
- ✅ No external API calls
- ✅ All data stored locally
- ✅ HIPAA-friendly design

## 📱 Example Queries

Perfect for questions like:
- "When did my child last have the flu and what treatment did we use?"
- "What was my blood pressure at my last visit?"
- "Show me all allergy information for my family"
- "What vaccines did my daughter get this year?"
- "Find all visits related to headaches"

## 🆘 Troubleshooting

### Ollama not working:
1. Check if Ollama is running: `ollama list`
2. Start service: `ollama serve`
3. Test connection: `curl http://localhost:11434/api/tags`

### Documents not processing:
1. Check file format (PDF, DOCX, TXT only)
2. Verify file isn't password protected
3. Check file permissions

### Query not finding results:
1. Verify documents are added: `python src/cli.py list-patients`
2. Try broader search terms
3. Check patient name spelling

## 🏥 Medical Document Types

The system recognizes these document types:
- `general` - General medical records
- `visit_summary` - Doctor visit summaries
- `lab_results` - Laboratory test results
- `prescription` - Prescription records
- `imaging` - X-rays, MRI, CT scan reports
- `vaccination` - Vaccination records
- `allergy` - Allergy information

Specify type when adding documents:
```bash
# Windows
.\run.ps1 add-document "lab_results.pdf" --patient "John" --type "lab_results"

# Linux/Mac
./run.sh add-document "lab_results.pdf" --patient "John" --type "lab_results"
```
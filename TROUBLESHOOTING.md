# Common issues and solutions for the Medical Records RAG System

## Installation Issues

### "Ollama not found" error
**Solution**: 
1. Download Ollama from https://ollama.ai/
2. Install and restart your terminal
3. Run `ollama --version` to verify installation

### "No module named 'chromadb'" error
**Solution**: 
```bash
pip install -r requirements.txt
```

### Python version error
**Solution**: Ensure you have Python 3.8 or higher
```bash
python --version
```

## Document Processing Issues

### PDF files not extracting text
**Possible causes**:
- Scanned PDFs (image-based) - Set `ocr_enabled: true` in config
- Password-protected PDFs - Remove password protection first
- Corrupted PDF files - Try opening in a PDF viewer first

**Solutions**:
1. For scanned documents, enable OCR in `config/config.yaml`
2. Use `pdfplumber` fallback by updating requirements
3. Convert problematic PDFs to text format first

### "No text content extracted" error
**Solutions**:
1. Verify file is not empty or corrupted
2. Try converting to TXT format first
3. Check file permissions

## Query Issues

### "Ollama service not available"
**Solutions**:
1. Start Ollama: `ollama serve`
2. Check if running: `curl http://localhost:11434/api/tags`
3. Verify firewall isn't blocking port 11434

### Queries returning "No relevant records found"
**Solutions**:
1. Verify documents are added: `python src/cli.py list-patients`
2. Try broader search terms
3. Check patient name spelling
4. Lower similarity threshold in config

### Slow query responses
**Solutions**:
1. Use faster Ollama model (e.g., `mistral` instead of `llama2`)
2. Reduce `chunk_size` in config
3. Limit search results with `n_results`

## Performance Issues

### High memory usage
**Solutions**:
1. Use smaller embedding model in config
2. Reduce chunk size and overlap
3. Process documents in smaller batches

### Slow document processing
**Solutions**:
1. Process smaller files first
2. Convert large documents to text format
3. Use faster CPU or enable GPU if available

## Configuration Issues

### Config file not found
**Solution**: Copy `.env.example` to `.env` and update values

### Database permission errors
**Solution**: Ensure write permissions to `./data/vector_db/` directory

## Medical Query Examples

### Good queries:
- "When did John last have the flu?"
- "What medications is Sarah taking for allergies?"
- "Show me all visits for chest pain in 2023"

### Queries that might not work well:
- Too vague: "Tell me about health"
- Medical advice: "What should I do for fever?"
- Information not in records: "What's the weather?"

## Data Management

### Backing up data
```bash
python src/cli.py backup --backup-path "backup_$(date +%Y%m%d).json"
```

### Migrating data
1. Backup old system: `python src/cli.py backup`
2. Setup new system: `python setup.py`
3. Re-import documents manually (restore from backup not yet implemented)

### Deleting patient data
Currently requires manual database operations. Future versions will include:
```bash
python src/cli.py delete-patient "Patient Name"
```

## Advanced Configuration

### Using different Ollama models
Edit `config/config.yaml`:
```yaml
ollama:
  model: "mistral"  # or "codellama", "llama2-uncensored", etc.
```

### Adjusting similarity thresholds
```yaml
vector_db:
  min_similarity: 0.05  # Lower = more results, higher = more relevant
```

### Enabling document encryption
```yaml
privacy:
  encrypt_documents: true
```

## Getting Help

1. Check logs: `./logs/medical_rag.log`
2. Run system check: `python src/cli.py setup`
3. View system stats: `python src/cli.py stats`
4. Test Ollama directly: `ollama run llama2 "Hello"`

## Contact & Support

This is an open-source project. For issues:
1. Check this troubleshooting guide
2. Review system logs
3. Test components individually
4. Check Ollama documentation at https://ollama.ai/

Remember: All processing is done locally for privacy. No external services are contacted for support.
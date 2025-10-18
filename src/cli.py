"""
Command-line interface for the Medical Records RAG System.
Provides easy-to-use commands for adding documents and querying medical records.
"""

import click
import os
import sys
import logging
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.prompt import Prompt, Confirm
import json

# Add the src directory to the path so we can import our modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from query_interface import create_medical_query_interface
from ollama_client import check_ollama_setup
from rag_system import create_rag_system

# Setup rich console for beautiful output
console = Console()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('./logs/medical_rag.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


@click.group()
@click.version_option(version="1.0.0")
def cli():
    """
    Medical Records RAG System - Offline AI-powered medical records management.
    
    Store and query your family's medical records privately using local AI models.
    """
    # Create logs directory if it doesn't exist
    os.makedirs('./logs', exist_ok=True)


@cli.command()
def setup():
    """Check system setup and installation requirements."""
    console.print(Panel.fit("🏥 Medical Records RAG System Setup Check", style="bold blue"))
    
    # Check Ollama setup
    console.print("\n📡 Checking Ollama setup...")
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        task = progress.add_task("Checking Ollama...", total=None)
        ollama_status = check_ollama_setup()
        progress.update(task, completed=True)
    
    # Display Ollama status
    if ollama_status["ollama_running"]:
        console.print("✅ Ollama is running", style="green")
        
        if ollama_status["models_available"]:
            console.print(f"✅ Models available: {', '.join(ollama_status['models_available'])}", style="green")
        else:
            console.print("⚠️  No models installed", style="yellow")
            console.print("Run: ollama pull llama2", style="cyan")
    else:
        console.print("❌ Ollama not running", style="red")
        console.print("Please install and start Ollama from https://ollama.ai/", style="cyan")
    
    # Check dependencies
    console.print("\n📦 Checking Python dependencies...")
    
    required_packages = [
        "chromadb", "sentence-transformers", "ollama", "PyPDF2", 
        "python-docx", "pdfplumber", "nltk", "rich", "click"
    ]
    
    missing_packages = []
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
            
            __import__(import_name)
            console.print(f"✅ {package}", style="green")
        except ImportError:
            console.print(f"❌ {package}", style="red")
            missing_packages.append(package)
    
    if missing_packages:
        console.print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}", style="yellow")
        console.print("Run: pip install -r requirements.txt", style="cyan")
    
    # Check directories
    console.print("\n📁 Checking directories...")
    required_dirs = ["./data", "./data/documents", "./data/vector_db", "./config", "./logs"]
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            console.print(f"✅ {dir_path}", style="green")
        else:
            console.print(f"⚠️  {dir_path} (will be created)", style="yellow")
            os.makedirs(dir_path, exist_ok=True)
    
    # Overall status
    if ollama_status["setup_complete"] and not missing_packages:
        console.print("\n🎉 System setup complete! You can start adding documents.", style="bold green")
    else:
        console.print("\n⚠️  Setup incomplete. Please address the issues above.", style="bold yellow")


@cli.command()
@click.argument('file_path', type=click.Path(exists=True))
@click.option('--patient', '-p', required=True, help='Patient name')
@click.option('--type', '-t', default='general', help='Document type (general, visit_summary, lab_results, etc.)')
@click.option('--config', '-c', help='Path to config file')
def add_document(file_path: str, patient: str, type: str, config: Optional[str]):
    """Add a medical document to the system."""
    
    console.print(Panel.fit(f"📄 Adding Medical Document", style="bold blue"))
    console.print(f"File: {file_path}")
    console.print(f"Patient: {patient}")
    console.print(f"Type: {type}")
    
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            # Initialize system
            task1 = progress.add_task("Initializing system...", total=None)
            query_interface = create_medical_query_interface(config_path=config)
            progress.update(task1, completed=True)
            
            # Process document
            task2 = progress.add_task("Processing document...", total=None)
            success = query_interface.add_document(file_path, patient, type)
            progress.update(task2, completed=True)
        
        if success:
            console.print("✅ Document added successfully!", style="bold green")
            
            # Show quick stats
            stats = query_interface.rag_system.get_collection_stats()
            console.print(f"📊 Total documents in system: {stats.get('total_documents', 0)}")
            console.print(f"👥 Patients: {len(stats.get('patients', []))}")
            
        else:
            console.print("❌ Failed to add document", style="bold red")
            
    except Exception as e:
        console.print(f"❌ Error: {str(e)}", style="bold red")
        logger.error(f"Failed to add document: {e}")


@cli.command()
@click.argument('question')
@click.option('--patient', '-p', help='Filter by patient name')
@click.option('--config', '-c', help='Path to config file')
@click.option('--verbose', '-v', is_flag=True, help='Show detailed search results')
def query(question: str, patient: Optional[str], config: Optional[str], verbose: bool):
    """Query medical records using natural language."""
    
    console.print(Panel.fit(f"🔍 Medical Query", style="bold blue"))
    console.print(f"Question: {question}")
    if patient:
        console.print(f"Patient: {patient}")
    
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            # Initialize system
            task1 = progress.add_task("Initializing system...", total=None)
            query_interface = create_medical_query_interface(config_path=config)
            progress.update(task1, completed=True)
            
            # Process query
            task2 = progress.add_task("Searching records...", total=None)
            answer = query_interface.query(question, patient_name=patient)
            progress.update(task2, completed=True)
        
        # Display answer
        console.print("\n📋 Answer:", style="bold")
        console.print(Panel(answer, style="green"))
        
        if verbose:
            # Show search details
            search_results = query_interface.rag_system.search_documents(
                query=question, 
                patient_name=patient,
                n_results=5
            )
            
            if search_results:
                console.print(f"\n🔍 Found {len(search_results)} relevant records:")
                
                table = Table(show_header=True, header_style="bold magenta")
                table.add_column("File", style="cyan")
                table.add_column("Patient", style="yellow")
                table.add_column("Similarity", style="green")
                table.add_column("Preview", style="white")
                
                for result in search_results:
                    metadata = result['metadata']
                    preview = result['content'][:100] + "..." if len(result['content']) > 100 else result['content']
                    
                    table.add_row(
                        metadata.get('filename', 'Unknown'),
                        metadata.get('patient_name', 'Unknown'),
                        f"{result['similarity']:.3f}",
                        preview
                    )
                
                console.print(table)
            
    except Exception as e:
        console.print(f"❌ Error: {str(e)}", style="bold red")
        logger.error(f"Query failed: {e}")


@cli.command()
@click.option('--config', '-c', help='Path to config file')
def list_patients(config: Optional[str]):
    """List all patients in the system."""
    
    try:
        query_interface = create_medical_query_interface(config_path=config)
        stats = query_interface.rag_system.get_collection_stats()
        
        patients = stats.get('patients', [])
        
        if not patients:
            console.print("No patients found in the system.", style="yellow")
            return
        
        console.print(Panel.fit(f"👥 Patients in System ({len(patients)} total)", style="bold blue"))
        
        for patient in patients:
            # Get patient documents
            docs = query_interface.rag_system.get_patient_documents(patient)
            console.print(f"• {patient} ({len(docs)} document(s))", style="cyan")
        
    except Exception as e:
        console.print(f"❌ Error: {str(e)}", style="bold red")


@cli.command()
@click.argument('patient_name')
@click.option('--config', '-c', help='Path to config file')
def patient_summary(patient_name: str, config: Optional[str]):
    """Get a comprehensive summary for a patient."""
    
    console.print(Panel.fit(f"👤 Patient Summary: {patient_name}", style="bold blue"))
    
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Generating summary...", total=None)
            query_interface = create_medical_query_interface(config_path=config)
            summary_data = query_interface.get_patient_summary(patient_name)
            progress.update(task, completed=True)
        
        if "error" in summary_data:
            console.print(f"❌ {summary_data['error']}", style="bold red")
            return
        
        # Display summary
        console.print(f"\n📄 Documents: {summary_data['total_documents']}")
        
        console.print("\n📋 Medical Summary:", style="bold")
        console.print(Panel(summary_data['summary'], style="green"))
        
        # Show document list
        if summary_data['documents']:
            console.print("\n📁 Documents:", style="bold")
            
            table = Table(show_header=True, header_style="bold magenta")
            table.add_column("Filename", style="cyan")
            table.add_column("Type", style="yellow")
            table.add_column("Date Added", style="green")
            
            for doc in summary_data['documents']:
                table.add_row(
                    doc['filename'],
                    doc['document_type'],
                    doc['date_added'][:10] if doc['date_added'] else 'Unknown'
                )
            
            console.print(table)
        
    except Exception as e:
        console.print(f"❌ Error: {str(e)}", style="bold red")


@cli.command()
@click.argument('patient_name')
@click.option('--config', '-c', help='Path to config file')
def timeline(patient_name: str, config: Optional[str]):
    """Get a medical timeline for a patient."""
    
    console.print(Panel.fit(f"⏰ Medical Timeline: {patient_name}", style="bold blue"))
    
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Generating timeline...", total=None)
            query_interface = create_medical_query_interface(config_path=config)
            timeline_text = query_interface.get_timeline(patient_name)
            progress.update(task, completed=True)
        
        console.print("\n📅 Timeline:", style="bold")
        console.print(Panel(timeline_text, style="cyan"))
        
    except Exception as e:
        console.print(f"❌ Error: {str(e)}", style="bold red")


@cli.command()
@click.option('--config', '-c', help='Path to config file')
def stats(config: Optional[str]):
    """Show system statistics."""
    
    console.print(Panel.fit("📊 System Statistics", style="bold blue"))
    
    try:
        query_interface = create_medical_query_interface(config_path=config)
        status = query_interface.get_system_status()
        
        # Ollama status
        console.print("🤖 Ollama Status:", style="bold")
        if status['ollama']['available']:
            console.print("  ✅ Available", style="green")
            console.print(f"  📍 URL: {status['ollama']['config']['base_url']}")
            console.print(f"  🧠 Model: {status['ollama']['config']['model']}")
            console.print(f"  📚 Available models: {', '.join(status['ollama']['models'])}")
        else:
            console.print("  ❌ Not available", style="red")
        
        # RAG system status
        rag_stats = status['rag_system']
        console.print("\n💾 Database Status:", style="bold")
        console.print(f"  📄 Total chunks: {rag_stats.get('total_chunks', 0)}")
        console.print(f"  📁 Total documents: {rag_stats.get('total_documents', 0)}")
        console.print(f"  👥 Patients: {len(rag_stats.get('patients', []))}")
        
        if rag_stats.get('patients'):
            console.print(f"  📝 Patient list: {', '.join(rag_stats['patients'])}")
        
        # Document types
        if rag_stats.get('document_types'):
            console.print("\n📋 Document Types:", style="bold")
            for doc_type, count in rag_stats['document_types'].items():
                console.print(f"  • {doc_type}: {count}")
        
        # Date range
        date_range = rag_stats.get('date_range', {})
        if date_range.get('earliest') and date_range.get('latest'):
            console.print(f"\n📅 Date range: {date_range['earliest'][:10]} to {date_range['latest'][:10]}")
        
    except Exception as e:
        console.print(f"❌ Error: {str(e)}", style="bold red")


@cli.command()
@click.option('--backup-path', '-b', default='./backup_medical_records.json', help='Backup file path')
@click.option('--config', '-c', help='Path to config file')
def backup(backup_path: str, config: Optional[str]):
    """Create a backup of all medical records."""
    
    console.print(Panel.fit("💾 Creating Backup", style="bold blue"))
    console.print(f"Backup path: {backup_path}")
    
    if os.path.exists(backup_path):
        if not Confirm.ask(f"File {backup_path} already exists. Overwrite?"):
            console.print("Backup cancelled.", style="yellow")
            return
    
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Creating backup...", total=None)
            query_interface = create_medical_query_interface(config_path=config)
            success = query_interface.backup_data(backup_path)
            progress.update(task, completed=True)
        
        if success:
            console.print("✅ Backup created successfully!", style="bold green")
            file_size = os.path.getsize(backup_path)
            console.print(f"📁 File size: {file_size / 1024 / 1024:.2f} MB")
        else:
            console.print("❌ Backup failed", style="bold red")
    
    except Exception as e:
        console.print(f"❌ Error: {str(e)}", style="bold red")


@cli.command()
def interactive():
    """Start interactive mode for querying medical records."""
    
    console.print(Panel.fit("🏥 Interactive Medical Records Query", style="bold blue"))
    console.print("Type 'exit' to quit, 'help' for commands")
    
    try:
        query_interface = create_medical_query_interface()
        console.print("✅ System initialized successfully!", style="green")
        
        while True:
            console.print()
            question = Prompt.ask("[cyan]Ask a medical question")
            
            if question.lower() in ['exit', 'quit', 'q']:
                console.print("Goodbye! 👋", style="bold blue")
                break
            
            if question.lower() == 'help':
                console.print("""
Available commands:
• Ask any medical question about your records
• 'patients' - List all patients
• 'stats' - Show system statistics  
• 'exit' - Quit interactive mode
                """, style="cyan")
                continue
            
            if question.lower() == 'patients':
                stats = query_interface.rag_system.get_collection_stats()
                patients = stats.get('patients', [])
                if patients:
                    console.print(f"Patients: {', '.join(patients)}", style="cyan")
                else:
                    console.print("No patients found.", style="yellow")
                continue
            
            if question.lower() == 'stats':
                status = query_interface.get_system_status()
                rag_stats = status['rag_system']
                console.print(f"Documents: {rag_stats.get('total_documents', 0)}, "
                            f"Patients: {len(rag_stats.get('patients', []))}", style="cyan")
                continue
            
            # Process medical query
            with console.status("[bold green]Processing your question..."):
                answer = query_interface.query(question)
            
            console.print("\n📋 Answer:", style="bold")
            console.print(Panel(answer, style="green"))
    
    except KeyboardInterrupt:
        console.print("\n\nGoodbye! 👋", style="bold blue")
    except Exception as e:
        console.print(f"❌ Error: {str(e)}", style="bold red")


if __name__ == '__main__':
    cli()
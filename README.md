# 📑 PageIndex Starter Kit

**Production-ready document indexing for vectorless, reasoning-based RAG - clone and run in 60 seconds**

<div align="center">

[![Join The Agentic Advantage](https://img.shields.io/badge/JOIN-The_Agentic_Advantage-blue?style=for-the-badge)](https://www.skool.com/ai-elite-9507/about?ref=67521860944147018da6145e3db6e51c)

*Want to build real projects? Join builders who ship.*

</div>

---

## 🚀 Quick Start

```bash
# 1. Clone and enter directory
git clone https://github.com/yourusername/pageindex-starter-kit.git && cd pageindex-starter-kit

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the example
python examples/quickstart.py
```

That's it! You now have a working PageIndex system processing documents.

## 💡 What This Does

Traditional RAG relies on vector embeddings and similarity search. PageIndex takes a different approach:

- **Vectorless**: No embeddings, no vector databases
- **Reasoning-based**: Uses structured document indexes for intelligent retrieval
- **Fast**: Direct document access without similarity calculations
- **Accurate**: Context-aware retrieval based on document structure

## 📋 Code Examples

### Basic Usage

```python
from src.main import PageIndex

# Initialize the index
index = PageIndex()

# Add documents
index.add_document("doc1.txt", "Your document content here...")
index.add_document("doc2.pdf", "More document content...")

# Query with reasoning
results = index.query("What are the main findings?", reasoning=True)
print(results)
```

### Advanced Configuration

```python
from src.main import PageIndex

# Custom configuration
config = {
    "chunk_size": 1000,
    "overlap": 200,
    "reasoning_depth": 3,
    "index_type": "hierarchical"
}

index = PageIndex(config=config)

# Batch processing
documents = [
    ("research.pdf", "Research content..."),
    ("report.docx", "Report content..."),
    ("notes.txt", "Meeting notes...")
]

index.batch_add(documents)

# Complex query with filters
results = index.query(
    "Compare methodologies across documents",
    filters={"document_type": "research"},
    max_results=5
)
```

## 📁 Project Structure

```
pageindex-starter-kit/
├── src/
│   ├── __init__.py      # Package initialization
│   ├── main.py          # Core PageIndex class and logic
│   └── utils.py         # Helper functions and utilities
├── examples/
│   └── quickstart.py    # Ready-to-run example
├── requirements.txt     # Dependencies
└── README.md           # This file
```

### File Descriptions

**`src/main.py`** - The heart of the system. Contains the `PageIndex` class with methods for document ingestion, indexing, and reasoning-based retrieval.

**`src/utils.py`** - Supporting functions for text processing, document parsing, chunking strategies, and index optimization.

**`examples/quickstart.py`** - A complete working example that demonstrates document loading, indexing, and querying. Run this first to see the system in action.

## ⚙️ Configuration

Create a `config.py` file or pass configuration directly:

```python
CONFIG = {
    # Document Processing
    "chunk_size": 1000,          # Characters per chunk
    "chunk_overlap": 200,        # Overlap between chunks
    "min_chunk_size": 100,       # Minimum chunk size
    
    # Index Settings
    "index_type": "hierarchical", # "flat" or "hierarchical"
    "max_depth": 5,              # Maximum index depth
    "reasoning_depth": 3,        # Reasoning chain length
    
    # Performance
    "cache_size": 1000,          # Number of cached queries
    "batch_size": 50,            # Documents per batch
    "parallel_processing": True,  # Enable multiprocessing
    
    # Output
    "max_results": 10,           # Default result limit
    "include_metadata": True,    # Include document metadata
    "similarity_threshold": 0.7  # Relevance threshold
}
```

## 🔧 Advanced Usage

### Custom Document Processors

```python
from src.main import PageIndex
from src.utils import BaseProcessor

class CustomProcessor(BaseProcessor):
    def process(self, content, metadata):
        # Your custom processing logic
        return processed_content, enhanced_metadata

index = PageIndex()
index.add_processor("custom", CustomProcessor())
```

### Reasoning Chains

```python
# Enable detailed reasoning
results = index.query(
    "Analyze the correlation between X and Y",
    reasoning=True,
    reasoning_steps=True,  # Show reasoning process
    explain=True          # Include explanations
)

# Access reasoning chain
for step in results.reasoning_chain:
    print(f"Step {step.number}: {step.description}")
    print(f"Evidence: {step.evidence}")
```

## 🐛 Troubleshooting

### Common Issues

**Import Error: `ModuleNotFoundError`**
```bash
# Ensure you're in the project directory
cd pageindex-starter-kit
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python examples/quickstart.py
```

**Memory Issues with Large Documents**
```python
# Reduce chunk size and enable streaming
config = {
    "chunk_size": 500,
    "streaming": True,
    "memory_limit": "1GB"
}
```

**Slow Query Performance**
```python
# Enable caching and parallel processing
config = {
    "cache_size": 5000,
    "parallel_processing": True,
    "index_optimization": True
}
```

**Empty Results**
```python
# Lower similarity threshold
results = index.query(
    "your query",
    similarity_threshold=0.5,  # Lower threshold
    fuzzy_matching=True        # Enable fuzzy search
)
```

### Debug Mode

```python
import logging
logging.basicConfig(level=logging.DEBUG)

index = PageIndex(debug=True)
# Now you'll see detailed processing information
```

## 📊 Performance Tips

1. **Batch Processing**: Use `batch_add()` for multiple documents
2. **Caching**: Enable query caching for repeated searches
3. **Chunking**: Optimize chunk size based on your document types
4. **Indexing**: Use hierarchical indexing for large document sets
5. **Memory**: Monitor memory usage with large document collections

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📄 License

MIT License - see LICENSE file for details.

## 🔗 Links

- **Original Inspiration**: [VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex)
- **Documentation**: [Full Documentation](https://pageindex-docs.com)
- **Issues**: [GitHub Issues](https://github.com/yourusername/pageindex-starter-kit/issues)

---

<div align="center">

## Ready to Build Something Real?

This starter kit gets you started, but **shipping requires more than code**.

**[The Agentic Advantage](https://www.skool.com/ai-elite-9507/about?ref=67521860944147018da6145e3db6e51c)** is where serious builders:

- Get **weekly implementation guides** (not theory)
- Access **proven templates** that actually work
- Connect with **builders who ship**, not talkers
- Learn the **money-making patterns** others miss

[![Join Now](https://img.shields.io/badge/JOIN-The%20Agentic%20Advantage-green?style=for-the-badge)](https://www.skool.com/ai-elite-9507/about?ref=67521860944147018da6145e3db6e51c)

**Stop collecting tools. Start building.**

</div>
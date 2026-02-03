"""
PageIndex: Document Index for Vectorless, Reasoning-based RAG

This module provides the core PageIndex functionality for creating and managing
document indexes that support reasoning-based retrieval without vector embeddings.
"""

import json
import logging
import re
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from urllib.parse import urlparse

from .utils import (
    calculate_text_similarity,
    chunk_text,
    clean_text,
    extract_keywords,
    hash_content,
    setup_logging,
    validate_document_format,
)

logger = logging.getLogger(__name__)


@dataclass
class DocumentMetadata:
    """Metadata for indexed documents."""
    
    doc_id: str
    title: str
    source: str
    created_at: datetime
    updated_at: datetime
    content_hash: str
    size_bytes: int
    chunk_count: int
    keywords: List[str] = field(default_factory=list)
    tags: Set[str] = field(default_factory=set)
    custom_fields: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentChunk:
    """Represents a chunk of document content."""
    
    chunk_id: str
    doc_id: str
    content: str
    chunk_index: int
    start_pos: int
    end_pos: int
    keywords: List[str] = field(default_factory=list)
    context_before: str = ""
    context_after: str = ""


@dataclass
class SearchResult:
    """Search result with relevance scoring."""
    
    doc_id: str
    chunk_id: str
    content: str
    title: str
    source: str
    relevance_score: float
    matched_keywords: List[str] = field(default_factory=list)
    context: str = ""
    metadata: Optional[Dict[str, Any]] = None


class PageIndexError(Exception):
    """Base exception for PageIndex operations."""
    pass


class DocumentNotFoundError(PageIndexError):
    """Raised when a document is not found in the index."""
    pass


class InvalidDocumentError(PageIndexError):
    """Raised when document format is invalid."""
    pass


class PageIndex:
    """
    Main PageIndex class for vectorless, reasoning-based document retrieval.
    
    This class provides functionality to:
    - Index documents with metadata and chunking
    - Perform reasoning-based search without vector embeddings
    - Manage document lifecycle (add, update, remove)
    - Export/import index data
    """
    
    def __init__(
        self,
        index_path: Union[str, Path] = "pageindex.db",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        max_workers: int = 4,
        enable_logging: bool = True
    ) -> None:
        """
        Initialize PageIndex.
        
        Args:
            index_path: Path to SQLite database file
            chunk_size: Size of text chunks in characters
            chunk_overlap: Overlap between chunks in characters
            max_workers: Maximum number of worker threads
            enable_logging: Whether to enable logging
        """
        self.index_path = Path(index_path)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_workers = max_workers
        self._lock = threading.RLock()
        
        if enable_logging:
            setup_logging()
            
        self._init_database()
        logger.info(f"PageIndex initialized with database: {self.index_path}")
    
    def _init_database(self) -> None:
        """Initialize SQLite database with required tables."""
        with sqlite3.connect(self.index_path) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL,
                    updated_at TIMESTAMP NOT NULL,
                    content_hash TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    keywords TEXT,
                    tags TEXT,
                    custom_fields TEXT
                );
                
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    start_pos INTEGER NOT NULL,
                    end_pos INTEGER NOT NULL,
                    keywords TEXT,
                    context_before TEXT,
                    context_after TEXT,
                    FOREIGN KEY (doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
                );
                
                CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash);
                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_content ON chunks(content);
                
                PRAGMA foreign_keys = ON;
            """)
    
    def add_document(
        self,
        content: str,
        title: str,
        source: str,
        doc_id: Optional[str] = None,
        tags: Optional[Set[str]] = None,
        custom_fields: Optional[Dict[str, Any]] = None,
        force_update: bool = False
    ) -> str:
        """
        Add a document to the index.
        
        Args:
            content: Document content
            title: Document title
            source: Document source (URL, file path, etc.)
            doc_id: Optional custom document ID
            tags: Optional set of tags
            custom_fields: Optional custom metadata fields
            force_update: Whether to force update if document exists
            
        Returns:
            Document ID
            
        Raises:
            InvalidDocumentError: If document format is invalid
            PageIndexError: If document already exists and force_update is False
        """
        if not validate_document_format(content, title, source):
            raise InvalidDocumentError("Invalid document format")
        
        content = clean_text(content)
        content_hash = hash_content(content)
        
        if doc_id is None:
            doc_id = content_hash[:16]
        
        tags = tags or set()
        custom_fields = custom_fields or {}
        
        with self._lock:
            # Check if document already exists
            if not force_update and self._document_exists(doc_id):
                raise PageIndexError(f"Document {doc_id} already exists")
            
            # Extract keywords from content
            keywords = extract_keywords(content, max_keywords=50)
            
            # Create chunks
            chunks = self._create_chunks(content, doc_id)
            
            # Create metadata
            now = datetime.utcnow()
            metadata = DocumentMetadata(
                doc_id=doc_id,
                title=title,
                source=source,
                created_at=now,
                updated_at=now,
                content_hash=content_hash,
                size_bytes=len(content.encode('utf-8')),
                chunk_count=len(chunks),
                keywords=keywords,
                tags=tags,
                custom_fields=custom_fields
            )
            
            # Store in database
            self._store_document(metadata, chunks)
            
        logger.info(f"Added document {doc_id} with {len(chunks)} chunks")
        return doc_id
    
    def remove_document(self, doc_id: str) -> bool:
        """
        Remove a document from the index.
        
        Args:
            doc_id: Document ID to remove
            
        Returns:
            True if document was removed, False if not found
        """
        with self._lock:
            with sqlite3.connect(self.index_path) as conn:
                cursor = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
                removed = cursor.rowcount > 0
                
        if removed:
            logger.info(f"Removed document {doc_id}")
        else:
            logger.warning(f"Document {doc_id} not found for removal")
            
        return removed
    
    def search(
        self,
        query: str,
        max_results: int = 10,
        min_score: float = 0.1,
        include_context: bool = True,
        filter_tags: Optional[Set[str]] = None
    ) -> List[SearchResult]:
        """
        Search for documents using reasoning-based retrieval.
        
        Args:
            query: Search query
            max_results: Maximum number of results to return
            min_score: Minimum relevance score threshold
            include_context: Whether to include surrounding context
            filter_tags: Optional tags to filter by
            
        Returns:
            List of search results ordered by relevance
        """
        query = clean_text(query)
        query_keywords = extract_keywords(query, max_keywords=20)
        
        results = []
        
        with sqlite3.connect(self.index_path) as conn:
            conn.row_factory = sqlite3.Row
            
            # Build query with optional tag filtering
            base_query = """
                SELECT d.doc_id, d.title, d.source, d.keywords as doc_keywords,
                       c.chunk_id, c.content, c.keywords as chunk_keywords,
                       c.context_before, c.context_after
                FROM documents d
                JOIN chunks c ON d.doc_id = c.doc_id
            """
            
            params = []
            if filter_tags:
                tag_conditions = []
                for tag in filter_tags:
                    tag_conditions.append("d.tags LIKE ?")
                    params.append(f"%{tag}%")
                base_query += " WHERE " + " OR ".join(tag_conditions)
            
            for row in conn.execute(base_query, params):
                # Calculate relevance score
                score = self._calculate_relevance_score(
                    query, query_keywords, row
                )
                
                if score >= min_score:
                    # Find matched keywords
                    doc_keywords = json.loads(row['doc_keywords'] or '[]')
                    chunk_keywords = json.loads(row['chunk_keywords'] or '[]')
                    all_keywords = set(doc_keywords + chunk_keywords)
                    matched_keywords = [kw for kw in query_keywords if kw in all_keywords]
                    
                    # Build context
                    context = ""
                    if include_context:
                        context = f"{row['context_before']}\n{row['content']}\n{row['context_after']}"
                        context = context.strip()
                    
                    result = SearchResult(
                        doc_id=row['doc_id'],
                        chunk_id=row['chunk_id'],
                        content=row['content'],
                        title=row['title'],
                        source=row['source'],
                        relevance_score=score,
                        matched_keywords=matched_keywords,
                        context=context
                    )
                    results.append(result)
        
        # Sort by relevance score and limit results
        results.sort(key=lambda x: x.relevance_score, reverse=True)
        return results[:max_results]
    
    def get_document_metadata(self, doc_id: str) -> DocumentMetadata:
        """
        Get metadata for a specific document.
        
        Args:
            doc_id: Document ID
            
        Returns:
            Document metadata
            
        Raises:
            DocumentNotFoundError: If document is not found
        """
        with sqlite3.connect(self.index_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            
            if not row:
                raise DocumentNotFoundError(f"Document {doc_id} not found")
            
            return DocumentMetadata(
                doc_id=row['doc_id'],
                title=row['title'],
                source=row['source'],
                created_at=datetime.fromisoformat(row['created_at']),
                updated_at=datetime.fromisoformat(row['updated_at']),
                content_hash=row['content_hash'],
                size_bytes=row['size_bytes'],
                chunk_count=row['chunk_count'],
                keywords=json.loads(row['keywords'] or '[]'),
                tags=set(json.loads(row['tags'] or '[]')),
                custom_fields=json.loads(row['custom_fields'] or '{}')
            )
    
    def list_documents(self, limit: int = 100, offset: int = 0) -> List[DocumentMetadata]:
        """
        List documents in the index.
        
        Args:
            limit: Maximum number of documents to return
            offset: Number of documents to skip
            
        Returns:
            List of document metadata
        """
        documents = []
        
        with sqlite3.connect(self.index_path) as conn:
            conn.row_factory = sqlite3.Row
            
            for row in conn.execute(
                "SELECT * FROM documents ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                (limit, offset)
            ):
                metadata = DocumentMetadata(
                    doc_id=row['doc_id'],
                    title=row['title'],
                    source=row['source'],
                    created_at=datetime.fromisoformat(row['created_at']),
                    updated_at=datetime.fromisoformat(row['updated_at']),
                    content_hash=row['content_hash'],
                    size_bytes=row['size_bytes'],
                    chunk_count=row['chunk_count'],
                    keywords=json.loads(row['keywords'] or '[]'),
                    tags=set(json.loads(row['tags'] or '[]')),
                    custom_fields=json.loads(row['custom_fields'] or '{}')
                )
                documents.append(metadata)
        
        return documents
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get index statistics.
        
        Returns:
            Dictionary with index statistics
        """
        with sqlite3.connect(self.index_path) as conn:
            doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            
            size_stats = conn.execute(
                "SELECT SUM(size_bytes), AVG(size_bytes), MAX(size_bytes) FROM documents"
            ).fetchone()
            
            total_size, avg_size, max_size = size_stats
            
        return {
            "document_count": doc_count,
            "chunk_count": chunk_count,
            "total_size_bytes": total_size or 0,
            "average_document_size": avg_size or 0,
            "largest_document_size": max_size or 0,
            "index_file_size": self.index_path.stat().st_size if self.index_path.exists() else 0,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap
        }
    
    def export_index(self, export_path: Union[str, Path]) -> None:
        """
        Export index to JSON file.
        
        Args:
            export_path: Path to export file
        """
        export_data = {
            "metadata": {
                "export_date": datetime.utcnow().isoformat(),
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap
            },
            "documents": [],
            "chunks": []
        }
        
        with sqlite3.connect(self.index_path) as conn:
            conn.row_factory = sqlite3.Row
            
            
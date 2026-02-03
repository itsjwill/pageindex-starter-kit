"""
Utility functions for PageIndex toolkit.

This module provides helper functions for document processing, text manipulation,
file operations, and other common tasks used throughout the PageIndex system.
"""

import hashlib
import json
import logging
import os
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, Iterator, Tuple
from urllib.parse import urlparse

import tiktoken


# Configure logging
logger = logging.getLogger(__name__)


class TextProcessor:
    """Text processing utilities for document analysis and preparation."""
    
    def __init__(self, model_name: str = "gpt-4"):
        """Initialize text processor with tokenizer for the specified model."""
        try:
            self.encoding = tiktoken.encoding_for_model(model_name)
        except KeyError:
            logger.warning(f"Model {model_name} not found, using cl100k_base encoding")
            self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def normalize_text(self, text: str) -> str:
        """
        Normalize text by removing extra whitespace and special characters.
        
        Args:
            text: Input text to normalize
            
        Returns:
            Normalized text string
        """
        if not text:
            return ""
        
        # Normalize unicode characters
        text = unicodedata.normalize('NFKC', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove non-printable characters except newlines and tabs
        text = re.sub(r'[^\x20-\x7E\n\t]', '', text)
        
        return text.strip()
    
    def extract_sentences(self, text: str) -> List[str]:
        """
        Extract sentences from text using regex patterns.
        
        Args:
            text: Input text to split into sentences
            
        Returns:
            List of sentence strings
        """
        if not text:
            return []
        
        # Simple sentence splitting pattern
        sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z])'
        sentences = re.split(sentence_pattern, text)
        
        # Clean and filter sentences
        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 10:  # Filter out very short sentences
                cleaned_sentences.append(sentence)
        
        return cleaned_sentences
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text using the configured tokenizer.
        
        Args:
            text: Input text to count tokens for
            
        Returns:
            Number of tokens
        """
        if not text:
            return 0
        
        try:
            return len(self.encoding.encode(text))
        except Exception as e:
            logger.error(f"Error counting tokens: {e}")
            # Fallback to approximate word count * 1.3
            return int(len(text.split()) * 1.3)
    
    def truncate_text(self, text: str, max_tokens: int) -> str:
        """
        Truncate text to fit within token limit.
        
        Args:
            text: Input text to truncate
            max_tokens: Maximum number of tokens allowed
            
        Returns:
            Truncated text
        """
        if not text:
            return ""
        
        try:
            tokens = self.encoding.encode(text)
            if len(tokens) <= max_tokens:
                return text
            
            truncated_tokens = tokens[:max_tokens]
            return self.encoding.decode(truncated_tokens)
        except Exception as e:
            logger.error(f"Error truncating text: {e}")
            # Fallback to character-based truncation
            approx_chars = int(max_tokens * 3.5)  # Rough estimate
            return text[:approx_chars] + "..." if len(text) > approx_chars else text


class DocumentHasher:
    """Utilities for generating consistent document hashes and IDs."""
    
    @staticmethod
    def generate_content_hash(content: str) -> str:
        """
        Generate SHA-256 hash of document content.
        
        Args:
            content: Document content to hash
            
        Returns:
            Hexadecimal hash string
        """
        if not content:
            return ""
        
        content_bytes = content.encode('utf-8')
        return hashlib.sha256(content_bytes).hexdigest()
    
    @staticmethod
    def generate_document_id(title: str, content: str) -> str:
        """
        Generate unique document ID based on title and content.
        
        Args:
            title: Document title
            content: Document content
            
        Returns:
            Unique document ID
        """
        combined = f"{title}::{content[:500]}"  # Use first 500 chars for ID
        return DocumentHasher.generate_content_hash(combined)[:16]  # Short ID
    
    @staticmethod
    def generate_chunk_id(document_id: str, chunk_index: int) -> str:
        """
        Generate unique chunk ID within a document.
        
        Args:
            document_id: Parent document ID
            chunk_index: Index of chunk within document
            
        Returns:
            Unique chunk ID
        """
        return f"{document_id}_chunk_{chunk_index:04d}"


class FileManager:
    """File and directory management utilities."""
    
    @staticmethod
    def ensure_directory(path: Union[str, Path]) -> Path:
        """
        Ensure directory exists, create if it doesn't.
        
        Args:
            path: Directory path to ensure
            
        Returns:
            Path object of the directory
        """
        path_obj = Path(path)
        path_obj.mkdir(parents=True, exist_ok=True)
        return path_obj
    
    @staticmethod
    def safe_filename(filename: str) -> str:
        """
        Create safe filename by removing/replacing invalid characters.
        
        Args:
            filename: Original filename
            
        Returns:
            Safe filename string
        """
        # Remove or replace invalid characters
        safe_name = re.sub(r'[<>:"/\\|?*]', '_', filename)
        safe_name = re.sub(r'\s+', '_', safe_name)
        safe_name = safe_name.strip('._')
        
        # Ensure filename isn't too long
        if len(safe_name) > 200:
            name_part, ext = os.path.splitext(safe_name)
            safe_name = name_part[:200-len(ext)] + ext
        
        return safe_name or "unnamed_file"
    
    @staticmethod
    def get_file_info(file_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Get comprehensive file information.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Dictionary with file information
        """
        path_obj = Path(file_path)
        
        if not path_obj.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        stat = path_obj.stat()
        
        return {
            "name": path_obj.name,
            "stem": path_obj.stem,
            "suffix": path_obj.suffix,
            "size_bytes": stat.st_size,
            "size_human": FileManager.format_file_size(stat.st_size),
            "created": datetime.fromtimestamp(stat.st_ctime),
            "modified": datetime.fromtimestamp(stat.st_mtime),
            "is_file": path_obj.is_file(),
            "is_dir": path_obj.is_dir(),
            "absolute_path": str(path_obj.absolute())
        }
    
    @staticmethod
    def format_file_size(size_bytes: int) -> str:
        """
        Format file size in human-readable format.
        
        Args:
            size_bytes: File size in bytes
            
        Returns:
            Formatted size string
        """
        if size_bytes == 0:
            return "0 B"
        
        units = ["B", "KB", "MB", "GB", "TB"]
        unit_index = 0
        size = float(size_bytes)
        
        while size >= 1024 and unit_index < len(units) - 1:
            size /= 1024
            unit_index += 1
        
        return f"{size:.1f} {units[unit_index]}"


class ConfigManager:
    """Configuration management utilities."""
    
    @staticmethod
    def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Load configuration from JSON file.
        
        Args:
            config_path: Path to configuration file
            
        Returns:
            Configuration dictionary
        """
        path_obj = Path(config_path)
        
        if not path_obj.exists():
            logger.warning(f"Config file not found: {config_path}")
            return {}
        
        try:
            with open(path_obj, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in config file {config_path}: {e}")
            return {}
        except Exception as e:
            logger.error(f"Error loading config file {config_path}: {e}")
            return {}
    
    @staticmethod
    def save_config(config: Dict[str, Any], config_path: Union[str, Path]) -> bool:
        """
        Save configuration to JSON file.
        
        Args:
            config: Configuration dictionary to save
            config_path: Path where to save configuration
            
        Returns:
            True if successful, False otherwise
        """
        try:
            path_obj = Path(config_path)
            FileManager.ensure_directory(path_obj.parent)
            
            with open(path_obj, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Configuration saved to {config_path}")
            return True
        except Exception as e:
            logger.error(f"Error saving config to {config_path}: {e}")
            return False
    
    @staticmethod
    def get_default_config() -> Dict[str, Any]:
        """
        Get default configuration for PageIndex.
        
        Returns:
            Default configuration dictionary
        """
        return {
            "processing": {
                "max_chunk_size": 1000,
                "chunk_overlap": 200,
                "min_chunk_size": 100,
                "max_tokens_per_chunk": 500
            },
            "indexing": {
                "enable_semantic_search": True,
                "enable_keyword_search": True,
                "index_metadata": True
            },
            "output": {
                "format": "json",
                "include_statistics": True,
                "pretty_print": True
            },
            "logging": {
                "level": "INFO",
                "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            }
        }


class URLValidator:
    """URL validation and processing utilities."""
    
    @staticmethod
    def is_valid_url(url: str) -> bool:
        """
        Check if string is a valid URL.
        
        Args:
            url: URL string to validate
            
        Returns:
            True if valid URL, False otherwise
        """
        try:
            result = urlparse(url)
            return all([result.scheme, result.netloc])
        except Exception:
            return False
    
    @staticmethod
    def normalize_url(url: str) -> str:
        """
        Normalize URL by removing fragments and query parameters.
        
        Args:
            url: URL to normalize
            
        Returns:
            Normalized URL string
        """
        try:
            parsed = urlparse(url)
            # Remove fragment and query
            normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
            return normalized.rstrip('/')
        except Exception:
            return url


def chunk_text_by_tokens(
    text: str,
    max_tokens: int = 500,
    overlap_tokens: int = 50,
    model_name: str = "gpt-4"
) -> Iterator[Tuple[str, int, int]]:
    """
    Chunk text by token count with overlap.
    
    Args:
        text: Text to chunk
        max_tokens: Maximum tokens per chunk
        overlap_tokens: Number of overlapping tokens between chunks
        model_name: Model name for tokenizer
        
    Yields:
        Tuples of (chunk_text, start_position, end_position)
    """
    if not text:
        return
    
    processor = TextProcessor(model_name)
    
    try:
        tokens = processor.encoding.encode(text)
        
        if len(tokens) <= max_tokens:
            yield (text, 0, len(text))
            return
        
        start = 0
        chunk_num = 0
        
        while start < len(tokens):
            end = min(start + max_tokens, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = processor.encoding.decode(chunk_tokens)
            
            # Calculate character positions (approximate)
            char_start = len(processor.encoding.decode(tokens[:start]))
            char_end = len(processor.encoding.decode(tokens[:end]))
            
            yield (chunk_text, char_start, char_end)
            
            # Move start position with overlap
            if end >= len(tokens):
                break
            
            start = end - overlap_tokens
            chunk_num += 1
            
    except Exception as e:
        logger.error(f"Error chunking text: {e}")
        # Fallback to simple word-based chunking
        words = text.split()
        approx_words_per_chunk = max_tokens // 2  # Rough estimate
        
        for i in range(0, len(words), approx_words_per_chunk):
            chunk_words = words[i:i + approx_words_per_chunk]
            chunk_text = ' '.join(chunk_words)
            
            char_start = len(' '.join(words[:i]))
            char_end = char_start + len(chunk_text)
            
            yield (chunk_text, char_start, char_end)


def extract_metadata_from_content(content: str) -> Dict[str, Any]:
    """
    Extract metadata from document content.
    
    Args:
        content: Document content to analyze
        
    Returns:
        Dictionary with extracted metadata
    """
    processor = TextProcessor()
    
    metadata = {
        "char_count": len(content),
        "word_count": len(content.split()),
        "token_count": processor.count_tokens(content),
        "sentence_count": len(processor.extract_sentences(content)),
        "paragraph_count": len([p for p in content.split('\n\n') if p.strip()]),
        "has_code": bool(re.search(r'```|`[^`]+`', content)),
        "has_urls": bool(re.search(r'https?://\S+', content)),
        "has_emails": bool(re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', content)),
        "language_hints": extract_language_hints(content),
        "content_hash": DocumentHasher.generate_content_hash(content)
    }
    
    return metadata


def extract_language_hints(text: str) -> List[str]:
    """
    Extract language hints from
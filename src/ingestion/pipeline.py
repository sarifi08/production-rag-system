"""
Document ingestion pipeline with multi-modal support.
Handles text, PDFs, images with OCR.
"""
from typing import List, Dict, Any, Optional
from pathlib import Path
from dataclasses import dataclass
import hashlib
from PIL import Image
import pytesseract
from pdf2image import convert_from_path
from loguru import logger

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader
)
from langchain_core.documents import Document


@dataclass
class DocumentMetadata:
    """Metadata for ingested documents."""
    source: str
    document_type: str  # 'text', 'pdf', 'image'
    page_number: Optional[int] = None
    chunk_id: Optional[str] = None
    file_hash: Optional[str] = None
    created_at: Optional[str] = None
    has_images: bool = False


class MultiModalIngestionPipeline:
    """Pipeline for ingesting and processing multi-modal documents."""
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        enable_ocr: bool = True
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.enable_ocr = enable_ocr
        
        # Text splitter for chunking
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
    def ingest_directory(
        self,
        directory_path: str,
        file_patterns: Optional[List[str]] = None
    ) -> List[Document]:
        """Ingest all documents from a directory."""
        if file_patterns is None:
            file_patterns = ["**/*.txt", "**/*.pdf", "**/*.png", "**/*.jpg"]
        
        all_documents = []
        directory = Path(directory_path)
        
        for pattern in file_patterns:
            for file_path in directory.glob(pattern):
                logger.info(f"Processing: {file_path}")
                try:
                    docs = self.ingest_file(str(file_path))
                    all_documents.extend(docs)
                    logger.info(f"✓ Processed {len(docs)} chunks from {file_path.name}")
                except Exception as e:
                    logger.error(f"✗ Failed to process {file_path}: {e}")
        
        logger.info(f"Total documents ingested: {len(all_documents)}")
        return all_documents
    
    def ingest_file(self, file_path: str) -> List[Document]:
        """Ingest a single file based on its type."""
        path = Path(file_path)
        suffix = path.suffix.lower()
        
        if suffix == ".txt":
            return self._ingest_text(file_path)
        elif suffix == ".pdf":
            return self._ingest_pdf(file_path)
        elif suffix in [".png", ".jpg", ".jpeg"]:
            return self._ingest_image(file_path)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")
    
    def _ingest_text(self, file_path: str) -> List[Document]:
        """Ingest plain text file."""
        loader = TextLoader(file_path, encoding="utf-8")
        documents = loader.load()
        
        # Add metadata
        file_hash = self._calculate_file_hash(file_path)
        for doc in documents:
            doc.metadata.update({
                "source": file_path,
                "document_type": "text",
                "file_hash": file_hash
            })
        
        # Split into chunks
        chunks = self.text_splitter.split_documents(documents)
        
        # Add chunk IDs
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = f"{file_hash}_{i}"
        
        return chunks
    
    def _ingest_pdf(self, file_path: str) -> List[Document]:
        """Ingest PDF file with optional OCR for images."""
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        
        file_hash = self._calculate_file_hash(file_path)
        
        # Process each page
        processed_docs = []
        for page_num, doc in enumerate(documents):
            # Add metadata
            doc.metadata.update({
                "source": file_path,
                "document_type": "pdf",
                "page_number": page_num + 1,
                "file_hash": file_hash
            })
            
            # Check if page has little text (might be scanned image)
            if len(doc.page_content.strip()) < 100 and self.enable_ocr:
                logger.info(f"Running OCR on page {page_num + 1}")
                ocr_text = self._ocr_pdf_page(file_path, page_num)
                if ocr_text:
                    doc.page_content = ocr_text
                    doc.metadata["has_images"] = True
            
            processed_docs.append(doc)
        
        # Split into chunks
        chunks = self.text_splitter.split_documents(processed_docs)
        
        # Add chunk IDs
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = f"{file_hash}_{i}"
        
        return chunks
    
    def _ingest_image(self, file_path: str) -> List[Document]:
        """Ingest image file with OCR."""
        if not self.enable_ocr:
            logger.warning("OCR is disabled, skipping image")
            return []
        
        try:
            # Run OCR
            image = Image.open(file_path)
            text = pytesseract.image_to_string(image)
            
            if not text.strip():
                logger.warning(f"No text extracted from {file_path}")
                return []
            
            file_hash = self._calculate_file_hash(file_path)
            
            # Create document
            doc = Document(
                page_content=text,
                metadata={
                    "source": file_path,
                    "document_type": "image",
                    "file_hash": file_hash,
                    "has_images": True
                }
            )
            
            # Split into chunks
            chunks = self.text_splitter.split_documents([doc])
            
            # Add chunk IDs
            for i, chunk in enumerate(chunks):
                chunk.metadata["chunk_id"] = f"{file_hash}_{i}"
            
            return chunks
            
        except Exception as e:
            logger.error(f"Failed to process image {file_path}: {e}")
            return []
    
    def _ocr_pdf_page(self, pdf_path: str, page_num: int) -> Optional[str]:
        """Run OCR on a specific PDF page."""
        try:
            # Convert PDF page to image
            images = convert_from_path(
                pdf_path,
                first_page=page_num + 1,
                last_page=page_num + 1
            )
            
            if not images:
                return None
            
            # Run OCR
            text = pytesseract.image_to_string(images[0])
            return text
            
        except Exception as e:
            logger.error(f"OCR failed for page {page_num}: {e}")
            return None
    
    def _calculate_file_hash(self, file_path: str) -> str:
        """Calculate MD5 hash of file for deduplication."""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()[:12]
    
    def deduplicate_documents(
        self,
        documents: List[Document]
    ) -> List[Document]:
        """Remove duplicate documents based on content hash."""
        seen_hashes = set()
        unique_docs = []
        
        for doc in documents:
            content_hash = hashlib.md5(
                doc.page_content.encode()
            ).hexdigest()
            
            if content_hash not in seen_hashes:
                seen_hashes.add(content_hash)
                unique_docs.append(doc)
        
        removed = len(documents) - len(unique_docs)
        if removed > 0:
            logger.info(f"Removed {removed} duplicate documents")
        
        return unique_docs


class DocumentPreprocessor:
    """Preprocess documents before embedding."""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize text."""
        # Remove excessive whitespace
        text = " ".join(text.split())
        
        # Remove special characters (keep basic punctuation)
        # This is a simple example - adjust based on your needs
        
        return text.strip()
    
    @staticmethod
    def add_context_metadata(
        doc: Document,
        additional_context: Optional[Dict[str, Any]] = None
    ) -> Document:
        """Add contextual metadata to document."""
        if additional_context:
            doc.metadata.update(additional_context)
        return doc


if __name__ == "__main__":
    # Test ingestion pipeline
    pipeline = MultiModalIngestionPipeline(
        chunk_size=512,
        chunk_overlap=50,
        enable_ocr=False  # Set to True if you have tesseract installed
    )
    
    # Test with a sample text
    test_file = "/tmp/test_doc.txt"
    Path(test_file).write_text(
        "This is a test document. " * 100 +
        "It has multiple sentences. " * 50
    )
    
    docs = pipeline.ingest_file(test_file)
    print(f"✅ Created {len(docs)} chunks from test document")
    print(f"Sample chunk: {docs[0].page_content[:100]}...")
    print(f"Metadata: {docs[0].metadata}")

from typing import Optional
from pathlib import Path

from langchain.document_loaders.csv_loader import CSVLoader
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.vectorstores.utils import DistanceStrategy


EMBEDDING_MODEL_NAME = "thenlper/gte-small"


def prep_vectorstore_csv(filepath: str) -> FAISS:
    """Take the CSV data and load it into the FAISS vector store using HuggingFace embeddings.
    
    Args:
        filepath: Path to the CSV file to ingest
        
    Returns:
        FAISS vector store configured for similarity search
        
    Raises:
        FileNotFoundError: If the CSV file doesn't exist
        ValueError: If the CSV is empty or malformed
        
    Note:
        Uses cosine similarity as Euclidean distance is less accurate 
        in multi-dimensional spaces with sparse vectors
    """
    csv_path = Path(filepath)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {filepath}")
    
    loader = CSVLoader(
        file_path=filepath, 
        encoding="utf-8", 
        csv_args={'delimiter': ','}
    )
    data = loader.load()
    
    if not data:
        raise ValueError(f"No data loaded from CSV: {filepath}")
    
    embeddings = HuggingFaceInstructEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        multi_process=True,
        model_kwargs={"device": "cuda"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = FAISS.from_documents(
        data, embeddings, distance_strategy=DistanceStrategy.COSINE
    )
    return vectorstore


def prep_vectorstore_excel(filepath: str, sheet_name: Optional[str] = None) -> FAISS:
    """TODO: Implement Excel ingestion into a FAISS vector store

    Expected behavior:
    - Load `.xlsx`/`.xls` file, optionally selecting a specific `sheet_name` (default: first sheet)
    - Chunk rows or cells into documents similarly to CSV path
    - Embed with HuggingFaceInstructEmbeddings (model: EMBEDDING_MODEL_NAME)
    - Build FAISS with DistanceStrategy.COSINE and return the vectorstore

    This mirrors `prep_vectorstore_csv` but for Excel files to broaden data source support.
    """
    raise NotImplementedError("TODO: Implement Excel to FAISS ingestion (sheet selection supported)")

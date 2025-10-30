from datetime import datetime
import hashlib
import os
import re
import tempfile
import uuid
from typing import Optional
from collections import Counter
from fastapi import UploadFile, HTTPException
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
import numpy as np
from openai import AzureOpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue, SparseVectorParams, SparseIndexParams, SparseVector
from sentence_transformers import CrossEncoder
import torch
from transformers import AutoTokenizer, AutoModel
from .config import settings

# Configuration - Qdrant
QDRANT_PATH = "./qdrant_storage"
COLLECTION_NAME = "PDFDocuments"

# Global variables
model = None
tokenizer = None
reranker = None
azure_client = None
qdrant_client = None

def init_rag():
    global model, tokenizer, reranker, azure_client, qdrant_client

    print(f"[{datetime.now()}] 📦 Loading embedding model...")
    model_name = "google/embeddinggemma-300m"
    print(f"[{datetime.now()}] - Model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=settings.HF_TOKEN)
    print(f"[{datetime.now()}] ✅ Tokenizer loaded successfully")
    model = AutoModel.from_pretrained(model_name, token=settings.HF_TOKEN)
    print(f"[{datetime.now()}] ✅ Embedding model loaded successfully")

    print(f"\n[{datetime.now()}] 🔄 Loading reranker model...")
    reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    print(f"[{datetime.now()}] ✅ Reranker model loaded successfully")

    print(f"\n[{datetime.now()}] 🤖 Configuring Azure OpenAI client...")
    azure_client = AzureOpenAI(
        api_key=settings.AZURE_OPENAI_API_KEY,
        api_version=settings.AZURE_OPENAI_API_VERSION,
        azure_endpoint=settings.AZURE_OPENAI_ENDPOINT
    )
    print(f"[{datetime.now()}] ✅ Azure OpenAI client configured successfully")

    print(f"\n[{datetime.now()}] 🔗 Connecting to Qdrant...")
    print(f"[{datetime.now()}] - Storage path: {QDRANT_PATH}")
    qdrant_client = QdrantClient(path=QDRANT_PATH)
    print(f"[{datetime.now()}] ✅ Qdrant connection established")

def collection_exists():
    collections = qdrant_client.get_collections().collections
    return any(col.name == COLLECTION_NAME for col in collections)

def embed(text):
    print(f"[{datetime.now()}] 🔢 Generating embedding for text (length: {len(text)} chars)...")
    text = f"search_document: {text}"
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        embeddings = outputs.last_hidden_state
        attention_mask = inputs['attention_mask']
        mask_expanded = attention_mask.unsqueeze(-1).expand(embeddings.size()).float()
        sum_embeddings = torch.sum(embeddings * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        embedding = (sum_embeddings / sum_mask).squeeze()
        embedding = torch.nn.functional.normalize(embedding, p=2, dim=0)
    print(f"[{datetime.now()}] ✅ Embedding generated (shape: {embedding.shape})")
    return embedding.numpy()

def get_content_hash(text):
    return hashlib.md5(text.strip().encode()).hexdigest()

def create_sparse_vector(text):
    """Create BM25-style sparse vector from text"""
    # Simple tokenization and term frequency calculation
    tokens = re.findall(r'\w+', text.lower())
    term_freq = Counter(tokens)

    # Create sparse vector: {term_hash: tf-idf score}
    sparse_vector = {}
    for term, freq in term_freq.items():
        # Use hash of term as index
        term_hash = hash(term) % (2**31)  # Keep it within reasonable bounds
        # Simple TF scoring (can be enhanced with IDF)
        sparse_vector[term_hash] = float(freq)

    # Convert to Qdrant sparse vector format
    indices = list(sparse_vector.keys())
    values = list(sparse_vector.values())

    return indices, values

def clean_metadata(chunk):
    """Extract only useful metadata information"""
    cleaned_metadata = {
        'source': chunk.metadata.get('source', 'Unknown'),
    }

    # Extract useful info from dl_meta if it exists
    dl_meta = chunk.metadata.get('dl_meta', {})

    # Add headings (very useful for context)
    if 'headings' in dl_meta and dl_meta['headings']:
        cleaned_metadata['headings'] = dl_meta['headings']

    # Add page numbers (useful for reference)
    doc_items = dl_meta.get('doc_items', [])
    if doc_items:
        page_numbers = set()
        for item in doc_items:
            prov = item.get('prov', [])
            for p in prov:
                if 'page_no' in p:
                    page_numbers.add(p['page_no'])
        if page_numbers:
            cleaned_metadata['pages'] = sorted(list(page_numbers))

    # Add content type/label (useful to know if it's text, a table, etc.)
    if doc_items and 'label' in doc_items[0]:
        cleaned_metadata['content_type'] = doc_items[0]['label']

    return cleaned_metadata

async def process_and_upload_document(file: UploadFile):
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
        content = await file.read()
        tmp_file.write(content)
        tmp_path = tmp_file.name

    pdf_opts = PdfPipelineOptions()
    pdf_opts.do_ocr = True
    pdf_opts.do_table_structure = True
    pdf_opts.table_structure_options.mode = TableFormerMode.ACCURATE

    hf_tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(
            "google/embeddinggemma-300m",
            token=settings.HF_TOKEN
        ),
        max_tokens=512
    )

    chunker = HybridChunker(
        tokenizer=hf_tokenizer,
        merge_peers=True
    )

    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts)}
    )

    loader = DoclingLoader(
        file_path=tmp_path,
        converter=converter,
        export_type=ExportType.DOC_CHUNKS,
        chunker=chunker
    )
    docs = loader.load()

    for doc in docs:
        doc.metadata = clean_metadata(doc)

    seen_hashes = set()
    unique_docs = []
    for doc in docs:
        content_hash = get_content_hash(doc.page_content)
        if content_hash not in seen_hashes:
            seen_hashes.add(content_hash)
            unique_docs.append(doc)
    docs = unique_docs

    embeddings = [embed(d.page_content) for d in docs]
    vector_size = len(embeddings[0])

    if not collection_exists():
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": VectorParams(size=vector_size, distance=Distance.COSINE),
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(
                    index=SparseIndexParams(
                        on_disk=False,
                    )
                )
            }
        )

    points = []
    for i, (doc, emb) in enumerate(zip(docs, embeddings)):
        sparse_indices, sparse_values = create_sparse_vector(doc.page_content)
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector={
                    "dense": emb.tolist(),
                    "sparse": {
                        "indices": sparse_indices,
                        "values": sparse_values
                    }
                },
                payload={
                    "content": doc.page_content,
                    "chunk_id": i,
                    "metadata": doc.metadata
                }
            )
        )

    qdrant_client.upsert(
        collection_name=COLLECTION_NAME,
        wait=True,
        points=points
    )

    os.unlink(tmp_path)
    return len(docs)

async def search_and_query(query: str, top_k: int):
    if not collection_exists():
        raise HTTPException(status_code=400, detail="No document uploaded yet")

    query_text = f"search_query: {query}"
    query_vector = embed(query_text).tolist()
    query_sparse_indices, query_sparse_values = create_sparse_vector(query)

    dense_results = qdrant_client.search(
        collection_name=COLLECTION_NAME,
        query_vector=("dense", query_vector),
        limit=50,
        with_payload=True
    )

    sparse_results = qdrant_client.search(
        collection_name=COLLECTION_NAME,
        query_vector=("sparse", SparseVector(
            indices=query_sparse_indices,
            values=query_sparse_values
        )),
        limit=50,
        with_payload=True
    )

    seen_ids = set()
    combined_results = []
    for point in dense_results:
        if point.id not in seen_ids:
            seen_ids.add(point.id)
            combined_results.append(point)
    for point in sparse_results:
        if point.id not in seen_ids:
            seen_ids.add(point.id)
            combined_results.append(point)

    results_to_rerank = [(point.payload['content'], point) for point in combined_results]
    pairs = [[query, content] for content, _ in results_to_rerank]
    rerank_scores = reranker.predict(pairs)

    reranked_results = [(score, point) for score, (_, point) in zip(rerank_scores, results_to_rerank)]
    reranked_results.sort(key=lambda x: x[0], reverse=True)
    top_results = reranked_results[:top_k]

    context = "\n\n---\n\n".join([
        f"[Chunk {i+1}]\n{point.payload['content']}"
        for i, (_, point) in enumerate(top_results)
    ])

    prompt = f"""You are a helpful AI assistant. Answer the question based on the provided context.

Context:
{context}

Question: {query}

Instructions:
- Provide a clear, accurate, and comprehensive answer
- If context lacks information, state it explicitly
- Be concise but informative

Answer:"""

    response = azure_client.chat.completions.create(
        model=settings.AZURE_OPENAI_DEPLOYMENT,
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant that answers questions based on the provided context."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
        max_tokens=1000
    )

    answer = response.choices[0].message.content
    sources = [
        {
            "chunk_id": point.payload.get('chunk_id', 'N/A'),
            "score": float(score),
            "preview": point.payload['content'][:200],
            "metadata": point.payload.get('metadata', {})
        }
        for score, point in top_results
    ]

    return answer, sources

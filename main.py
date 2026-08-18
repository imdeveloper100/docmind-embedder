import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field

from chunking import split_text

load_dotenv()

EMBEDDING_MODEL = "mistral-embed"
# Mistral exposes an OpenAI-compatible surface, so the OpenAI SDK works verbatim.
MISTRAL_BASE_URL = "https://api.mistral.ai/v1"

logger = logging.getLogger("docmind-embedder")

_client: OpenAI | None = None


def get_client() -> OpenAI:
    """Lazy client so missing env vars do not crash the whole serverless import."""
    global _client
    if _client is None:
        api_key = os.getenv("MISTRAL_API_KEY")
        if not api_key:
            raise HTTPException(
                status_code=503,
                detail="MISTRAL_API_KEY is not set. Add it in Vercel Project Settings → Environment Variables.",
            )
        _client = OpenAI(api_key=api_key, base_url=MISTRAL_BASE_URL)
    return _client


app = FastAPI(title="docmind-embedder")

# Dev only: the service is expected to sit behind an authenticated backend.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChunkAndEmbedRequest(BaseModel):
    text: str
    documentId: str


class Chunk(BaseModel):
    text: str
    embedding: list[float]


class ChunkAndEmbedResponse(BaseModel):
    chunks: list[Chunk]


class EmbedQueryRequest(BaseModel):
    query: str = Field(min_length=1)


class EmbedQueryResponse(BaseModel):
    embedding: list[float]


def embed(texts: list[str]) -> list[list[float]]:
    try:
        response = get_client().embeddings.create(model=EMBEDDING_MODEL, input=texts)
    except OpenAIError as exc:
        logger.exception("Embedding request failed")
        raise HTTPException(status_code=502, detail=f"Embedding failed: {exc}") from exc
    return [item.embedding for item in response.data]


@app.get("/")
@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "mistralConfigured": "yes" if os.getenv("MISTRAL_API_KEY") else "no",
    }


@app.post("/chunk-and-embed", response_model=ChunkAndEmbedResponse)
def chunk_and_embed(body: ChunkAndEmbedRequest) -> ChunkAndEmbedResponse:
    chunk_texts = split_text(body.text)
    if not chunk_texts:
        raise HTTPException(status_code=400, detail="text is empty")

    logger.info("Embedding %d chunks for document %s", len(chunk_texts), body.documentId)
    embeddings = embed(chunk_texts)

    return ChunkAndEmbedResponse(
        chunks=[
            Chunk(text=text, embedding=embedding)
            for text, embedding in zip(chunk_texts, embeddings)
        ]
    )


@app.post("/embed-query", response_model=EmbedQueryResponse)
def embed_query(body: EmbedQueryRequest) -> EmbedQueryResponse:
    return EmbedQueryResponse(embedding=embed([body.query])[0])

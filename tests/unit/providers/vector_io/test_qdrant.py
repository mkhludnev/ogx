# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from qdrant_client import AsyncQdrantClient, models

from ogx.core.storage.datatypes import KVStoreReference
from ogx.providers.remote.vector_io.qdrant import qdrant as qdrant_module
from ogx.providers.remote.vector_io.qdrant.config import QdrantVectorIOConfig
from ogx.providers.remote.vector_io.qdrant.qdrant import QdrantIndex, QdrantVectorIOAdapter, convert_id
from ogx.providers.utils.memory.vector_store import ChunkForDeletion
from ogx_api import ChunkMetadata, EmbeddedChunk, VectorStore

QDRANT_URL = "http://localhost:6333"


def _vector_store() -> VectorStore:
    # Each test gets its own collection so repeated runs against a persistent
    # Qdrant instance do not see points left over from an earlier test.
    return VectorStore(
        identifier=f"test-store-{uuid.uuid4().hex}",
        provider_id="test_provider",
        embedding_model="test_model",
        embedding_dimension=4,
    )


def _chunk(chunk_id: str) -> EmbeddedChunk:
    return EmbeddedChunk(
        content=f"content of {chunk_id}",
        chunk_id=chunk_id,
        metadata={"document_id": "doc-1"},
        chunk_metadata=ChunkMetadata(document_id="doc-1", chunk_id=chunk_id),
        embedding=[0.1, 0.2, 0.3, 0.4],
        embedding_model="test-model",
        embedding_dimension=4,
    )


@pytest.fixture
async def remote_client():
    client = AsyncQdrantClient(url=QDRANT_URL)
    try:
        yield client
    finally:
        await client.close()


@pytest.fixture
async def qdrant_index(remote_client):
    store = _vector_store()
    index = QdrantIndex(remote_client, store)
    await index.initialize()
    try:
        yield index
    finally:
        await remote_client.delete_collection(collection_name=store.identifier)


# ---------------------------------------------------------------------------
# QdrantIndex: the payload index must use Qdrant's text index type, and
# delete_chunks must address the deterministic UUID point ids built from the
# chunk ids.
# ---------------------------------------------------------------------------


async def test_initialize_creates_collection_and_payload_index(qdrant_index):
    collection = await qdrant_index.client.get_collection(qdrant_index.collection_name)

    assert collection.config.params.vectors.size == 4
    payload_index = collection.payload_schema["chunk_content.content"]
    assert payload_index.data_type == models.PayloadSchemaType.TEXT
    assert payload_index.params.type == models.TextIndexType.TEXT


async def test_initialize_skips_when_collection_exists(remote_client):
    store = _vector_store()
    index = QdrantIndex(remote_client, store)
    await index.initialize()

    # A second initialization must be a no-op rather than trying to recreate
    # the collection or payload index.
    await QdrantIndex(remote_client, store).initialize()

    collection = await remote_client.get_collection(store.identifier)
    assert "chunk_content.content" in collection.payload_schema
    await remote_client.delete_collection(collection_name=store.identifier)


async def test_delete_chunks_removes_expected_point_ids(qdrant_index):
    await qdrant_index.add_chunks([_chunk("chunk-1"), _chunk("chunk-2")])

    await qdrant_index.delete_chunks([ChunkForDeletion(chunk_id="chunk-1", document_id="doc-1")])

    remaining = await qdrant_index.client.retrieve(
        collection_name=qdrant_index.collection_name,
        ids=[convert_id("chunk-1"), convert_id("chunk-2")],
        with_payload=True,
    )
    assert [str(point.id) for point in remaining] == [convert_id("chunk-2")]
    assert remaining[0].payload["_chunk_id"] == "chunk-2"


def test_convert_id_is_deterministic_and_valid_uuid():
    first = convert_id("some-chunk-id")
    assert first == convert_id("some-chunk-id")
    uuid.UUID(first)


# ---------------------------------------------------------------------------
# QdrantVectorIOAdapter: the client is Optional and accessed through _client(),
# so use before initialize() fails with a clean error instead of an
# AttributeError.
# ---------------------------------------------------------------------------


def _make_adapter() -> QdrantVectorIOAdapter:
    config = QdrantVectorIOConfig(url=QDRANT_URL, persistence=KVStoreReference(backend="kv_default", namespace="ns"))
    return QdrantVectorIOAdapter(config=config, inference_api=MagicMock(), files_api=None)


def test_client_accessor_raises_before_initialize():
    adapter = _make_adapter()

    with pytest.raises(RuntimeError, match="Qdrant client not initialized"):
        adapter._client()


async def test_shutdown_raises_before_initialize():
    adapter = _make_adapter()

    with pytest.raises(RuntimeError, match="Qdrant client not initialized"):
        await adapter.shutdown()


async def test_register_vector_store_raises_before_initialize():
    adapter = _make_adapter()

    with pytest.raises(RuntimeError, match="KVStore not initialized"):
        await adapter.register_vector_store(_vector_store())


async def test_initialize_creates_remote_client(monkeypatch: pytest.MonkeyPatch):
    kvstore = AsyncMock()
    kvstore.values_in_range.return_value = []
    monkeypatch.setattr(qdrant_module, "kvstore_impl", AsyncMock(return_value=kvstore))
    adapter = _make_adapter()
    monkeypatch.setattr(adapter, "initialize_openai_vector_stores", AsyncMock())

    await adapter.initialize()

    try:
        assert isinstance(adapter._client(), AsyncQdrantClient)
        assert adapter.cache == {}
    finally:
        await adapter._client().close()

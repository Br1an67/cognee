"""Unit tests for LangchainChunker."""

import pytest
from uuid import uuid4
from unittest.mock import MagicMock, patch

from cognee.modules.chunking.LangchainChunker import LangchainChunker
from cognee.modules.data.processing.document_types import Document


@pytest.fixture
def make_text_generator():
    """Factory for async text generators."""

    def _factory(*texts):
        async def gen():
            for text in texts:
                yield text

        return gen

    return _factory


async def collect_chunks(chunker):
    """Consume async generator and return list of chunks."""
    chunks = []
    async for chunk in chunker.read():
        chunks.append(chunk)
    return chunks


@pytest.mark.asyncio
async def test_empty_input_produces_no_chunks(make_text_generator):
    """Empty input should yield no chunks."""
    document = Document(
        id=uuid4(),
        name="test_document",
        raw_data_location="/test/path",
        external_metadata=None,
        mime_type="text/plain",
    )
    get_text = make_text_generator("")
    chunker = LangchainChunker(
        document, get_text, max_chunk_tokens=512, chunk_size=1024, chunk_overlap=10
    )
    chunks = await collect_chunks(chunker)

    assert len(chunks) == 0, "Empty input should produce no chunks"


@pytest.mark.asyncio
async def test_single_word_input_emits_one_chunk(make_text_generator):
    """Single word input should produce exactly one chunk."""
    text = "Hello"
    document = Document(
        id=uuid4(),
        name="test_document",
        raw_data_location="/test/path",
        external_metadata=None,
        mime_type="text/plain",
    )
    get_text = make_text_generator(text)

    # Mock the vector engine to avoid dependency on actual embedding engine
    mock_embedding_engine = MagicMock()
    mock_embedding_engine.tokenizer.count_tokens.return_value = 1

    with patch(
        "cognee.modules.chunking.LangchainChunker.get_vector_engine"
    ) as mock_get_vector_engine:
        mock_get_vector_engine.return_value.embedding_engine = mock_embedding_engine
        chunker = LangchainChunker(
            document, get_text, max_chunk_tokens=512, chunk_size=1024, chunk_overlap=10
        )
        chunks = await collect_chunks(chunker)

    assert len(chunks) == 1, "Single word should produce exactly one chunk"
    assert chunks[0].text == text, "Chunk text should match input"
    assert chunks[0].chunk_index == 0, "First chunk should have index 0"
    assert chunks[0].word_count == 1, "Word count should be 1"
    assert chunks[0].token_count == 1, "Token count should be 1"


@pytest.mark.asyncio
async def test_short_text_below_limit_emits_one_chunk(make_text_generator):
    """Short text below token limit should emit exactly one chunk."""
    text = "This is a simple test sentence with multiple words."
    document = Document(
        id=uuid4(),
        name="test_document",
        raw_data_location="/test/path",
        external_metadata=None,
        mime_type="text/plain",
    )
    get_text = make_text_generator(text)

    # Mock the vector engine
    mock_embedding_engine = MagicMock()
    mock_embedding_engine.tokenizer.count_tokens.return_value = 10

    with patch(
        "cognee.modules.chunking.LangchainChunker.get_vector_engine"
    ) as mock_get_vector_engine:
        mock_get_vector_engine.return_value.embedding_engine = mock_embedding_engine
        chunker = LangchainChunker(
            document, get_text, max_chunk_tokens=512, chunk_size=1024, chunk_overlap=10
        )
        chunks = await collect_chunks(chunker)

    assert len(chunks) == 1, "Short text should produce exactly one chunk"
    assert chunks[0].chunk_index == 0, "First chunk should have index 0"
    assert chunks[0].token_count == 10, "Token count should match mocked value"


@pytest.mark.asyncio
async def test_long_text_produces_multiple_chunks(make_text_generator):
    """Long text should be split into multiple chunks."""
    # Create text that will be split by langchain
    text = " ".join(["word"] * 100)
    document = Document(
        id=uuid4(),
        name="test_document",
        raw_data_location="/test/path",
        external_metadata=None,
        mime_type="text/plain",
    )
    get_text = make_text_generator(text)

    # Mock the vector engine
    mock_embedding_engine = MagicMock()
    # Each chunk will have different token counts
    token_counts = [30, 30, 20]
    mock_embedding_engine.tokenizer.count_tokens.side_effect = token_counts

    with patch(
        "cognee.modules.chunking.LangchainChunker.get_vector_engine"
    ) as mock_get_vector_engine:
        mock_get_vector_engine.return_value.embedding_engine = mock_embedding_engine
        # Use small chunk_size to force splitting
        chunker = LangchainChunker(
            document, get_text, max_chunk_tokens=512, chunk_size=50, chunk_overlap=5
        )
        chunks = await collect_chunks(chunker)

    assert len(chunks) > 1, "Long text should produce multiple chunks"
    assert all(c.chunk_index == i for i, c in enumerate(chunks)), (
        "Chunk indices should be sequential"
    )


@pytest.mark.asyncio
async def test_chunk_respects_max_token_limit(make_text_generator):
    """Chunks should respect max_chunk_tokens limit."""
    text = "This is a test."
    document = Document(
        id=uuid4(),
        name="test_document",
        raw_data_location="/test/path",
        external_metadata=None,
        mime_type="text/plain",
    )
    get_text = make_text_generator(text)

    # Mock the vector engine
    mock_embedding_engine = MagicMock()
    mock_embedding_engine.tokenizer.count_tokens.return_value = 5

    with patch(
        "cognee.modules.chunking.LangchainChunker.get_vector_engine"
    ) as mock_get_vector_engine:
        mock_get_vector_engine.return_value.embedding_engine = mock_embedding_engine
        chunker = LangchainChunker(
            document, get_text, max_chunk_tokens=10, chunk_size=1024, chunk_overlap=0
        )
        chunks = await collect_chunks(chunker)

    assert len(chunks) == 1, "Should produce one chunk"
    assert chunks[0].token_count <= 10, "Chunk token count should not exceed max_chunk_tokens"


@pytest.mark.asyncio
async def test_oversized_chunk_raises_error(make_text_generator):
    """Chunk larger than max_chunk_tokens should raise ValueError."""
    text = "This is a test."
    document = Document(
        id=uuid4(),
        name="test_document",
        raw_data_location="/test/path",
        external_metadata=None,
        mime_type="text/plain",
    )
    get_text = make_text_generator(text)

    # Mock the vector engine with token count exceeding limit
    mock_embedding_engine = MagicMock()
    mock_embedding_engine.tokenizer.count_tokens.return_value = 100

    with patch(
        "cognee.modules.chunking.LangchainChunker.get_vector_engine"
    ) as mock_get_vector_engine:
        mock_get_vector_engine.return_value.embedding_engine = mock_embedding_engine
        chunker = LangchainChunker(
            document, get_text, max_chunk_tokens=10, chunk_size=1024, chunk_overlap=0
        )

        with pytest.raises(ValueError) as exc_info:
            await collect_chunks(chunker)

        assert "larger than the maximum" in str(exc_info.value), (
            "Error message should mention token limit"
        )


@pytest.mark.asyncio
async def test_chunk_metadata_is_set_correctly(make_text_generator):
    """Chunks should have correct metadata."""
    text = "Test sentence."
    document = Document(
        id=uuid4(),
        name="test_document",
        raw_data_location="/test/path",
        external_metadata=None,
        mime_type="text/plain",
    )
    get_text = make_text_generator(text)

    # Mock the vector engine
    mock_embedding_engine = MagicMock()
    mock_embedding_engine.tokenizer.count_tokens.return_value = 3

    with patch(
        "cognee.modules.chunking.LangchainChunker.get_vector_engine"
    ) as mock_get_vector_engine:
        mock_get_vector_engine.return_value.embedding_engine = mock_embedding_engine
        chunker = LangchainChunker(
            document, get_text, max_chunk_tokens=512, chunk_size=1024, chunk_overlap=10
        )
        chunks = await collect_chunks(chunker)

    assert len(chunks) == 1, "Should produce one chunk"
    chunk = chunks[0]
    assert chunk.is_part_of == document, "Chunk should reference parent document"
    assert chunk.cut_type == "missing", "Cut type should be 'missing'"
    assert chunk.contains == [], "Contains should be empty list"
    assert chunk.metadata == {"index_fields": ["text"]}, "Metadata should have index_fields"


@pytest.mark.asyncio
async def test_chunk_ids_are_unique(make_text_generator):
    """Each chunk should have a unique ID."""
    text = " ".join(["word"] * 100)
    document = Document(
        id=uuid4(),
        name="test_document",
        raw_data_location="/test/path",
        external_metadata=None,
        mime_type="text/plain",
    )
    get_text = make_text_generator(text)

    # Mock the vector engine
    mock_embedding_engine = MagicMock()
    mock_embedding_engine.tokenizer.count_tokens.side_effect = [30, 30, 20]

    with patch(
        "cognee.modules.chunking.LangchainChunker.get_vector_engine"
    ) as mock_get_vector_engine:
        mock_get_vector_engine.return_value.embedding_engine = mock_embedding_engine
        chunker = LangchainChunker(
            document, get_text, max_chunk_tokens=512, chunk_size=50, chunk_overlap=5
        )
        chunks = await collect_chunks(chunker)

    chunk_ids = [chunk.id for chunk in chunks]
    assert len(chunk_ids) == len(set(chunk_ids)), "All chunk IDs should be unique"


@pytest.mark.asyncio
async def test_different_chunk_size_configurations(make_text_generator):
    """Different chunk_size parameters should affect splitting behavior."""
    text = " ".join(["word"] * 50)
    document = Document(
        id=uuid4(),
        name="test_document",
        raw_data_location="/test/path",
        external_metadata=None,
        mime_type="text/plain",
    )

    # Mock the vector engine
    mock_embedding_engine = MagicMock()
    mock_embedding_engine.tokenizer.count_tokens.return_value = 25

    with patch(
        "cognee.modules.chunking.LangchainChunker.get_vector_engine"
    ) as mock_get_vector_engine:
        mock_get_vector_engine.return_value.embedding_engine = mock_embedding_engine

        # Test with small chunk_size
        get_text_small = make_text_generator(text)
        chunker_small = LangchainChunker(
            document, get_text_small, max_chunk_tokens=512, chunk_size=20, chunk_overlap=2
        )
        chunks_small = await collect_chunks(chunker_small)

        # Test with large chunk_size
        mock_embedding_engine.tokenizer.count_tokens.return_value = 50
        get_text_large = make_text_generator(text)
        chunker_large = LangchainChunker(
            document, get_text_large, max_chunk_tokens=512, chunk_size=100, chunk_overlap=10
        )
        chunks_large = await collect_chunks(chunker_large)

    assert len(chunks_small) >= len(chunks_large), (
        "Smaller chunk_size should produce more or equal chunks"
    )

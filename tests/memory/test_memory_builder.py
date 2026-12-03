from collections.abc import AsyncGenerator
from unittest.mock import patch

import ollama
import pytest

from personal_assistant.memory.memory_builder import MemoryBuilder
from personal_assistant.models.causalLM import causalLM
from personal_assistant.models.embeddingModel import embeddingModel


@pytest.fixture
def memory_builder():
    llm_model = causalLM()
    embedding_model = embeddingModel()
    return MemoryBuilder(llm_model=llm_model, embedding_model=embedding_model)

class MockEmbedding:
    def __init__(self):
        self.model_name = b"fake_name"
    async def __call__(self, content: str) -> bytes:
        return b"fake_embedding"
    
@pytest.mark.asyncio
async def test_create_memories_with_correct_response(memory_builder):

    async def mock_async_generator(
        context
    ) -> AsyncGenerator[ollama.ChatResponse, None]:

        chunks = [
            ollama.ChatResponse(
                model="test-model",
                created_at="2024-06-05T00:00:00Z",
                done=False,
                message=ollama.Message(
                    role="assistant",
                    content='[\n    {\n        "operation": "DELETE",\n        "memory_id": "002",',
                ),
            ),
            ollama.ChatResponse(
                model="test-model",
                created_at="2024-06-05T00:00:00Z",
                done=False,
                message=ollama.Message(
                    role="assistant",
                    content='\n        "content": "The user\'s name is Shiva Narayanan.",\n        "reason": "This memory duplicates the information already stored in mem_001, which preserves the more specific full-name information.",\n        "importance": 0.99\n    },',
                ),
            ),
            ollama.ChatResponse(
                model="test-model",
                created_at="2024-06-05T00:00:00Z",
                done=False,
                message=ollama.Message(
                    role="assistant",
                    content='\n    {\n        "operation": "UPDATE",\n        "memory_id": "001",\n        "content": "The user\'s full name is Vausdev Krishna.",',
                ),
            ),
            ollama.ChatResponse(
                model="test-model",
                created_at="2024-06-05T00:00:00Z",
                done=False,
                message=ollama.Message(
                    role="assistant",
                    content='\n        "reason": "This memory contains more specific information than the redundant one.",\n        "importance": 0.90\n    },',
                ),
            ),
            ollama.ChatResponse(
                model="test-model",
                created_at="2024-06-05T00:00:00Z",
                done=False,
                message=ollama.Message(
                    role="assistant",
                    content='\n    {\n        "operation": "ADD",\n        "memory_id": null,\n        "content": "The user lives in Dwaraka.",',
                ),
            ),
            ollama.ChatResponse(
                model="test-model",
                created_at="2024-06-05T00:00:00Z",
                done=False,
                message=ollama.Message(
                    role="assistant",
                    content='\n        "reason": "This is new information not captured by existing memories.",\n        "importance": 0.85\n    }\n]',
                ),
            ),
        ]

        for chunk in chunks:
            yield chunk

        yield ollama.ChatResponse(
            model="test-model",
            created_at="2024-06-05T00:00:00Z",
            done=True,
            message=ollama.Message(
                role="assistant",
                content="",
            ),
        )

    context = [{'role': 'user', 'content': 'My name is Vausdev Krishna, not Shiva Narayanan and I live in Dwaraka.'}]
    with patch.object(memory_builder, "llm_model", new=mock_async_generator), \
        patch.object(memory_builder, "embedding_model", new=MockEmbedding()):
        memories = await memory_builder.process_memory(context, episode_id="test_episode")
        assert isinstance(memories, dict)
        assert "add" in memories
        assert "update" in memories
        assert "delete" in memories

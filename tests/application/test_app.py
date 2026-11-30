import asyncio
from collections.abc import AsyncGenerator
from unittest.mock import MagicMock

import ollama
import pytest

from personal_assistant.application.app import Application


@pytest.fixture
def app(tmp_path):
    db_path = tmp_path / "test.db"
    return  Application(db_path=str(db_path))

def test_generate_response(app):
    """Test the generate_response method of the Application class."""
    query = "Hello"
    response = app.generate_response(query)
    assert isinstance(response, AsyncGenerator)

def test_episode_creation(app):
    """Test that an episode is created when the Application is initialized."""
    assert app.episode_id is not None
    assert app.started_at is not None
    assert app.ended_at is None

def test_episode_completion(app):
    """Test that an episode is marked as ended correctly."""
    db = app.db
    episode_id = app.episode_id
    asyncio.run(app.close_episode())
    
    episode = db.get_episode(episode_id) 

    assert episode is not None
    assert episode.ended_at is not None
    assert isinstance(episode.ended_at, str)

# Placeholder for additional tests related to message history
def test_generate_response_using_last_n_messages(app):
    """Test generating a response using the last few messages."""
    first_query = "The secret code is BLUE1234"
    app.generate_response(first_query)
    second_query = "What is the secret code I gave you?"
    response = app.generate_response(second_query)
    assert isinstance(response, AsyncGenerator)

def test_generate_response_web_search(app):
    """Test generating a response that triggers a web search tool call."""
    query = "Search for the latest news on AI"
    response = app.generate_response(query)
    assert isinstance(response, AsyncGenerator)

def test_generate_response_db_search(app):
    """Test generating a response that triggers a database search tool call."""
    query = "Search for messages containing the secret code"
    response = app.generate_response(query)
    assert isinstance(response, AsyncGenerator)

@pytest.mark.asyncio
async def test_process_memory(app):
    """Test the process_memory method of the Application class."""
    context = [
        {"role": "user", "content": "Remember this important detail."}
    ]

    # fake save_memories function
    async def mock_async_generator(
        context: str,
        final_response: bool = False,
        **kwargs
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
                    content='"content": "The user\'s name is Shiva Narayanan.",\n        "reason": "This memory duplicates the information already stored in mem_001, which preserves the more specific full-name information.",',
                ),
            ),
            ollama.ChatResponse(
                model="test-model",
                created_at="2024-06-05T00:00:00Z",
                done=False,
                message=ollama.Message(
                    role="assistant",
                    content='\n        "importance": 0.99\n    },\n    {\n        "operation": "UPDATE",\n        "memory_id": "001",',
                ),
            ),
            ollama.ChatResponse(
                model="test-model",
                created_at="2024-06-05T00:00:00Z",
                done=False,
                message=ollama.Message(
                    role="assistant",
                    content='"content": "The user\'s full name is Vausdev Krishna.",\n        "reason": "This memory contains more specific information than the redundant one.",',
                ),
            ),
            ollama.ChatResponse(
                model="test-model",
                created_at="2024-06-05T00:00:00Z",
                done=False,
                message=ollama.Message(
                    role="assistant",
                    content='\n        "importance": 0.90\n    },\n    {\n        "operation": "ADD",\n        "memory_id": null,',
                ),
            ),
            ollama.ChatResponse(
                model="test-model",
                created_at="2024-06-05T00:00:00Z",
                done=False,
                message=ollama.Message(
                    role="assistant",
                    content='"content": "The user lives in Dwaraka.",\n        "reason": "This is new information not captured by existing memories.",\n        "importance": 0.85\n    }\n]',
                ),
            ),
        ]
        
        for chunk in chunks:
            yield chunk

    app.response_generator.generate_response = mock_async_generator

    app.db.save_memory = MagicMock()
    app.db.update_memory = MagicMock()
    app.db.delete_memory = MagicMock()

    await app.process_memory(context)

    # DELETE
    app.db.delete_memory.assert_called_once_with("002")

    # UPDATE
    app.db.update_memory.assert_called_once()

    # ADD
    app.db.save_memory.assert_called_once()




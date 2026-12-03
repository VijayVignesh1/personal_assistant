import asyncio
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock

import pytest

from personal_assistant.application.app import Application
from personal_assistant.objects.memory import Memory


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
async def test_process_memory_background(app):
    """Test the process_memory method of the Application class."""
    context = [
        {"role": "user", "content": "Remember this important detail."}
    ]

    app.memory_builder.process_memory = AsyncMock(return_value={
        "update": [Memory(content="Updated content", timestamp="2024-06-01T00:00:00Z", importance=0.9, episode_id="test_episode", memory_id="001", embedding=[], model_name="test_model")],
        "delete": [Memory(content="To be deleted", timestamp="2024-06-01T00:00:00Z", importance=0.7, episode_id="test_episode", memory_id="002", embedding=[], model_name="test_model")],
        "add": [Memory(content="New content", timestamp="2024-06-01T00:00:00Z", importance=0.8, episode_id="test_episode", memory_id="003", embedding=[], model_name="test_model")]
    })

    app.db.save_memory = MagicMock()
    app.db.update_memory = MagicMock()
    app.db.delete_memory = MagicMock()

    await app.process_memory_background(context, episode_id="test_episode")

    # DELETE
    app.db.delete_memory.assert_called_once_with("002")

    # UPDATE
    app.db.update_memory.assert_called_once()

    # ADD
    app.db.save_memory.assert_called_once()




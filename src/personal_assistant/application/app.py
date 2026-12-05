import asyncio
import copy
import datetime
import inspect
import uuid
from collections.abc import AsyncGenerator, Callable, Coroutine
from functools import partial
from pathlib import Path
from typing import Any

from personal_assistant.db.db import Database
from personal_assistant.logging_config import setup_logger
from personal_assistant.memory.memory_builder import MemoryBuilder
from personal_assistant.models.causalLM import causalLM
from personal_assistant.models.embeddingModel import embeddingModel
from personal_assistant.objects.episode import Episode
from personal_assistant.objects.message import Message
from personal_assistant.response.response_generator import ResponseGenerator
from personal_assistant.retriever.retrieval import RetrievalMethod
from personal_assistant.tools.db_search import db_search
from personal_assistant.tools.web_search import web_search, web_search_tool  # noqa: F401

DATA_DIR = Path.home() / ".local" / "share" / "diary.AI"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "personal_assistant.db"

ToolFunction = (
    Callable[..., str]
    | Callable[..., Coroutine[Any, Any, str]]
)

class Application:
    def __init__(self, 
                 db_path: str | Path = DB_PATH,
                 llm_model_name: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
                 embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 retrieval_method: RetrievalMethod = "embedding",
                 ) -> None:
        """Initialize the Application class."""
        self.llm_model = causalLM(model_name=llm_model_name)
        self.embedding_model = embeddingModel(model_name=embedding_model_name)
        self.retrieval_method: RetrievalMethod = retrieval_method
        self.response_generator = ResponseGenerator(model=self.llm_model)
        self.tools=[web_search_tool]
        self.memory_builder = MemoryBuilder(llm_model=self.llm_model, embedding_model=self.embedding_model)
        self.db = Database(db_path=db_path)
        self.episode_id = str(uuid.uuid4())
        self.started_at = str(datetime.datetime.now(tz=datetime.UTC))
        self.ended_at: str | None = None
        self.logger = setup_logger()

        self.db.create_episode(Episode(episode_id=self.episode_id, started_at=self.started_at))

    async def process_memory_background(self, context: list[dict[str, str]], episode_id: str) -> None:
        """Process memory updates in the background."""
        try:
            # Process memory updates
            memory_dict = await self.memory_builder.process_memory(context, episode_id=episode_id)

            # Step 5a: Delete memories
            for memory in memory_dict.get("delete", []):
                self.db.delete_memory(memory.memory_id)

            # Step 5b: Update memories
            for memory in memory_dict.get("update", []):
                self.db.update_memory(memory)

            # Step 5c: Add memories
            self.db.save_memory(memory_dict.get("add", []))

        except ValueError as e:
            self.logger.error(f"Error processing memory updates: {e}")
            
    async def generate_response(self, query: str) -> AsyncGenerator[str, None]:
        """Generate a response based on the given query."""

        # step 1: add message to the episode
        message_id = str(uuid.uuid4())
        message_time = str(datetime.datetime.now(tz=datetime.UTC))
        self.db.add_message(Message(message_id=message_id, 
                                               episode_id=self.episode_id, 
                                               content=query, 
                                               timestamp=message_time,
                                               role='user'))

        last_messages = self.db.get_messages_by_episode(episode_id=self.episode_id)[-10:]
        context = []
        for message in last_messages:
            context.append({'role': message.role, 'content': message.content})

        # Step 2: Tool calling LLM
        tools_result = ""
        for _ in range(3):
            async for chunk in self.response_generator.generate_response([context[-1]], tools=self.tools, think=False):
                if chunk.message.tool_calls:
                    for tool in chunk.message.tool_calls:    
                        self.logger.debug(f"Calling tool function: {tool.function.name} with arguments: {tool.function.arguments}")
                        func: ToolFunction = globals()[tool.function.name]
                        # Execute the function
                        result = func(**tool.function.arguments)
                        tools_result += f"Tool: {tool.function.name}, Arguments: {tool.function.arguments}, Result: {result}\n"

        # Step 3: mandate db_search call
        # if "db_search" not in tools_result:
        func = partial(
            db_search,
            message_id=message_id,
            db=self.db,
            episode_id=self.episode_id,
            embedding_model=self.embedding_model,
            retrieval_method=self.retrieval_method,
            query=query
        )
        if inspect.iscoroutinefunction(func):
            result = await func(query=query)
        else:
            result = func(query=query)
        tools_result += f"Tool: db_search, Arguments: {{'query': query}}, Result: {result}\n"
        self.logger.debug(f"Tools result: {tools_result}")

        context.append({'role': 'user', 'content': tools_result})
        context.append({'role': 'user', 'content': last_messages[-1].content})

        # Step 4: Generate final response based on context and tools result
        stream = self.response_generator.generate_response(
            context,
            final_response=True,
            think=False
        )
        response = ""
        async for chunk in stream:
            response += chunk.message.content
            yield chunk.message.content

        # Step 5: Process memory updates based on the context
        asyncio.create_task(
            self.process_memory_background(copy.deepcopy(context), episode_id=self.episode_id)
        )

        # Step 6: add the generated response to the episode
        response_id = str(uuid.uuid4())
        response_time = str(datetime.datetime.now(tz=datetime.UTC))
        self.db.add_message(Message(message_id=response_id, 
                                    episode_id=self.episode_id, 
                                    content=response, 
                                    timestamp=response_time,
                                    role='assistant'))

    async def close_episode(self) -> None:
        """Ensure the episode is ended when closing the episode and create memories."""
        self.logger.info(f"Closing episode {self.episode_id} at {datetime.datetime.now(tz=datetime.UTC)!s}")
        self.ended_at = str(datetime.datetime.now(tz=datetime.UTC))
        self.db.close_episode(self.episode_id)

async def main() -> None:
    app = Application(llm_model_name="gemma4:e2b", 
                      embedding_model_name="Qwen/Qwen3-Embedding-0.6B",
                      retrieval_method="hybrid")
    response = ""
    async for chunk in app.generate_response("What are the best places to see in the cities I lived in the past? Search the web"):
        response += chunk
    print(response)

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
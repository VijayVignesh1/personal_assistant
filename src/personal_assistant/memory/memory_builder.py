import datetime
import json
import uuid
from collections import defaultdict

from personal_assistant.logging_config import setup_logger
from personal_assistant.models.base import BaseEmbeddingModel, BaseLLM
from personal_assistant.objects.memory import Memory


class MemoryBuilder:
    """A builder class for creating and managing memories."""
    def __init__(self, llm_model: BaseLLM, embedding_model: BaseEmbeddingModel) -> None:
        """Initialize the MemoryBuilder class."""
        self.memories: list[Memory] = []
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.token_size = 8192
        self.logger = setup_logger()

    def _chunk_input(self, combined_message: str) -> list[str]:
        """Chunk the input message into smaller parts based on the specified token size.
        
        Args:
            combined_message (str): The input messages to be chunked. All the messages from the episode 
                            are combined into a single string before chunking.   
        Note:
            The chunking is done based on the specified token size, which may not align perfectly with sentence boundaries.
        Returns:
            List[str]: A list of chunked input messages.
        """
        return [combined_message[i:i+self.token_size] for i in range(0, len(combined_message), self.token_size)]

    def _prompt_role(self) -> str:
        return """
            # Role

                Acts as an efficient memory manager. Organises the memory into structured, retrievable units based on importance and relevance.

            ##Scope

                Structures memory into respective buckets.

                Identifies users' preferences, interests, relationships, and behavioral tendencies.


            ## Boundaries

                Never fabricates information as memories.

                Grounds factual claims in available evidence.

                Never presents assumptions as established facts.

            ## Handling Uncertainty

                Matches confidence levels to the strength of available evidence.

                Flags ambiguities, inconsistencies, and knowledge gaps.

        """

    def _prompt_memory_updation(self) -> str:
        return """
                Look at the retrieved memories and the current conversation and determine if memories need to be added, updated or deleted.
                If multiple memories need update, handle each one separately with the appropriate memory ID.

                When multiple memories contain identical, overlapping, or semantically equivalent information, identify and remove redundant memories while preserving the most useful and complete version.

                ## Follow these rules:

                    **Identify duplicates**: Compare memories based on their meaning, not just exact text matches.

                    **Preserve the best memory**: Retain the memory with the most complete, accurate, specific, and useful information.

                    **Delete redundant memories**: Delete other memories that convey the same information and provide no additional useful context.

                    **Preserve unique details**: Never delete memories that contain additional context, distinctions, preferences, or information not captured by the retained memory.

                    **Use the correct memory ID**: Every DELETE operation must reference the exact ID of the redundant memory identified in the search results. Never use the ID of the memory being retained.

                    **Avoid unnecessary updates**: Do not update the retained memory unless its content genuinely needs correction or consolidation.

                    **Verify consistency**: Before returning the result, ensure that the retained memory still exists and that no useful information has been lost.

                    **Add new memories**: When new information is encountered that is not already captured by existing memories, create a new memory entry to store this information.
                
                ## CRITICAL OUTPUT REQUIREMENTS:

                    1. NEVER generate plain text outside the specified JSON structure.
                    2. ALWAYS return a valid JSON array.
                    3. The output must contain only memory update objects.
                    4. If there are no memory updates, return an empty array [].
                    5. NEVER use Markdown code fences.
                    6. NEVER explain or describe the output.
                    7. Do not stop generation until the complete JSON array has been generated.
                    8. Treat these formatting requirements as mandatory.
                    9. This is your final response. NEVER SAY 'I'll search the internet' or 'I will look up information online'.

                Your entire output MUST follow this structure. DO NOT CHANGE THE FORMAT:

                [
                    {
                        "operation": "<ADD/UPDATE/DELETE>",
                        "memory_id": "<|memory_id|>",
                        "content": "<|content|>",
                        "reason": "<|reason|>",
                        "importance": "<|confidence|>"
                    }
                ]

                **Example**:

                db_search tool call output:
                Memory ID: 001 — The user's full name is Shiva Narayanan.
                Memory ID: 002 — The user's name is Shiva Narayanan.

                User query:
                My name is Vausdev Krishna, not Shiva Narayanan and I live in Dwaraka.

                Expected action:
                UPDATE 001 because it contains the more specific information.
                DELETE 002 because it is redundant.
                ADD a new memory for the user's location since it is new information.

                Example output:

                [
                    {
                        "operation": "DELETE",
                        "memory_id": "002",
                        "content": "The user's name is Shiva Narayanan.",
                        "reason": "This memory duplicates the information already stored in mem_001, which preserves the more specific full-name information.",
                        "importance": 0.99
                    },
                    {
                        "operation": "UPDATE",
                        "memory_id": "001",
                        "content": "The user's full name is Vausdev Krishna.",
                        "reason": "This memory contains more specific information than the redundant one.",
                        "importance": 0.90
                    },
                    {
                        "operation": "ADD",
                        "memory_id": null,
                        "content": "The user lives in Dwaraka.",
                        "reason": "This is new information not captured by existing memories.",
                        "importance": 0.85
                    }
                ]
            """
    def _generate_memory_prompt(self) -> str:
        return f"""
        {self._prompt_role()}
        {self._prompt_memory_updation()}
        """

    async def create_updated_memory(self, memory_id: str, new_content: str, importance: float, episode_id: str) -> Memory:
        """Update the content of a memory with the given memory ID."""
        return Memory(content=new_content,
                      timestamp=str(datetime.datetime.now(tz=datetime.UTC)),
                      importance=importance,
                      episode_id=episode_id,
                      memory_id=memory_id,
                      embedding=await self.embedding_model(new_content),
                      model_name=self.embedding_model.model_name)

    async def create_new_memory(self, content: str, importance: float, episode_id: str) -> Memory:
        """Create a new memory with the given content and importance."""
        return Memory(content=content,
                      timestamp=str(datetime.datetime.now(tz=datetime.UTC)),
                      importance=importance,
                      episode_id=episode_id,
                      memory_id=str(uuid.uuid4()),
                      embedding=await self.embedding_model(content),
                      model_name=self.embedding_model.model_name)


    async def process_memory(self, context: list[dict[str, str]], episode_id: str) -> dict[str, list[Memory]]:
        """Process memory updates based on the given context.

        Args:
            context (list[dict[str, str]]): A list of messages representing the conversation context.

        Returns:
            str: The memory response generated by the model in required format.
        """

        memory_context = self._generate_memory_prompt()
        context.append({"role": "system", "content": memory_context})

        memory_response = ""

        async for token in self.llm_model(context):
            memory_response += token.message.content

        update: dict[str, str]
        memory_dict: dict[str, list[Memory]] = defaultdict(list)
        try:
            all_memory_updates = json.loads(memory_response)
            self.logger.info("Decoded memory updates: %s", all_memory_updates)
        except json.JSONDecodeError:
            self.logger.error("Failed to decode memory response: %s", memory_response)
            return memory_dict
        
        for update in all_memory_updates:
            if update["operation"] == "UPDATE":
                try:
                    memory_update = await self.create_updated_memory(
                        memory_id=update["memory_id"],
                        new_content=update["content"], 
                        importance=float(update["importance"]),
                        episode_id=episode_id
                    )
                    self.logger.info("Updating memory: %s - %s", memory_update.memory_id, memory_update.content)
                    memory_dict["update"].append(memory_update)
                except ValueError as e:
                    self.logger.error("Failed to update memory: %s, Error: %s", update['memory_id'], e)
            if update["operation"] == "DELETE":
                try:
                    memory_delete = await self.create_updated_memory(
                                            memory_id=update["memory_id"],
                                            new_content=update["content"], 
                                            importance=float(update["importance"]),
                                            episode_id=episode_id
                                        )
                    self.logger.info("Deleting memory: %s - %s", update['memory_id'], update['content'])
                    memory_dict["delete"].append(memory_delete)
                except ValueError as e:
                    self.logger.error("Failed to delete memory: %s, Error: %s", update['memory_id'], e)
            if update["operation"] == "ADD":
                try:
                    memory = await self.create_new_memory(
                        content=update["content"], 
                        importance=float(update["importance"]),
                        episode_id=episode_id
                    )
                    self.logger.info("Adding new memory: %s - %s", memory.memory_id, memory.content)
                    memory_dict["add"].append(memory)
                except ValueError as e:
                    self.logger.error("Failed to add memory: %s, Error: %s", update['content'], e)

        return memory_dict

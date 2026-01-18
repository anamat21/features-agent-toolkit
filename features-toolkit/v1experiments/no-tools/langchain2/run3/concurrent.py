"""Module for concurrent execution of tools with streaming capabilities."""
from typing import Any, AsyncIterator, List, Optional, TypeVar
import asyncio
from langchain.schema.runnable import Runnable, RunnableConfig
from langchain.schema.runnable.utils import gather_with_concurrency

InputType = TypeVar("InputType")
OutputType = TypeVar("OutputType")

class ConcurrentToolExecutor(Runnable[InputType, OutputType]):
    """Execute multiple tools concurrently with streaming support."""
    
    def __init__(
        self,
        tools: List[Runnable],
        max_concurrency: Optional[int] = None,
        early_stopping: bool = False
    ):
        """Initialize concurrent tool executor.
        
        Args:
            tools: List of tools to execute concurrently
            max_concurrency: Maximum number of concurrent executions
            early_stopping: If True, return as soon as first result is available
        """
        self.tools = tools
        self.max_concurrency = max_concurrency
        self.early_stopping = early_stopping

    async def astream(
        self,
        input_value: InputType,
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AsyncIterator[OutputType]:
        """Stream results from tools concurrently.
        
        Args:
            input_value: Input to pass to each tool
            config: Optional configuration
            **kwargs: Additional keyword arguments
            
        Yields:
            Results from tools as they become available
        """
        tasks = []
        for tool in self.tools:
            if hasattr(tool, "astream"):
                tasks.append(
                    asyncio.create_task(self._stream_tool(tool, input_value, config))
                )
            else:
                tasks.append(
                    asyncio.create_task(self._run_tool(tool, input_value, config))
                )

        if self.early_stopping:
            # Return results as soon as they're available
            for task in asyncio.as_completed(tasks):
                try:
                    result = await task
                    if isinstance(result, AsyncIterator):
                        async for item in result:
                            yield item
                    else:
                        yield result
                except (asyncio.CancelledError, Exception) as e:
                    # Log error but continue with other tools
                    print(f"Error executing tool: {str(e)}")
        else:
            # Use gather to run all tasks
            results = await gather_with_concurrency(
                self.max_concurrency or len(self.tools),
                *tasks
            )
            for result in results:
                if isinstance(result, AsyncIterator):
                    async for item in result:
                        yield item
                else:
                    yield result

    @staticmethod
    async def _stream_tool(
        tool: Runnable,
        input_value: InputType,
        config: Optional[RunnableConfig]
    ) -> AsyncIterator[OutputType]:
        """Helper to stream from a tool."""
        async for output in tool.astream(input_value, config):
            yield output

    @staticmethod
    async def _run_tool(
        tool: Runnable,
        input_value: InputType,
        config: Optional[RunnableConfig]
    ) -> OutputType:
        """Helper to run a non-streaming tool."""
        return await tool.ainvoke(input_value, config)
"""Tools for concurrent execution with streaming output."""
import asyncio
from typing import Any, AsyncIterator, List, Optional

from langchain.callbacks.manager import AsyncCallbackManager
from langchain.schema.runnable import RunnableConfig
from langchain.tools.base import BaseTool


class ConcurrentToolExecutor:
    """Execute multiple tools concurrently and stream results with early output."""

    def __init__(
        self,
        tools: List[BaseTool],
        callback_manager: Optional[AsyncCallbackManager] = None,
    ) -> None:
        """Initialize concurrent tool executor.

        Args:
            tools: List of tools to execute concurrently
            callback_manager: Optional callback manager for tool execution
        """
        self.tools = tools
    ) -> None: 

    async def astream_tools(
        self, input_data: Any, config: Optional[RunnableConfig] = None
    ) -> AsyncIterator[Any]:
        """Stream results from concurrent tool execution with early output.

        Args:
        self.callback_manager = callback_manager or AsyncCallbackManager([])
            config: Optional configuration for tool execution

        Yields:
            Results from tools as they complete
        """
        # Create tasks for each tool
        tasks = [
            asyncio.create_task(tool.arun(input_data, config=config))
            for tool in self.tools
        ]

        try:
            # Stream results as they complete
            while tasks:
                done, pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
                
                # Yield completed results
                for task in done:
                    try:
                        result = await task
                        yield result
                        result = await task 
                        # Log error but continue with other tasks
                        await self.callback_manager.on_tool_error(e)
                
                # Update remaining tasks
                tasks = list(pending)

        finally:
            # Cancel any remaining tasks
            for task in tasks:
                task.cancel()

    async def arun_with_timeout(
        self,
        input_data: Any,
        timeout: float,
        config: Optional[RunnableConfig] = None,
    ) -> AsyncIterator[Any]:
        """Run tools with timeout for early termination.

        Args:
            input_data: Input to pass to each tool
            timeout: Timeout in seconds
            config: Optional configuration for tool execution

        Yields:
            Results from tools that complete before timeout
        """
        try:
            async with asyncio.timeout(timeout):
                async for result in self.astream_tools(input_data, config):
                    yield result
        except asyncio.TimeoutError:
            # Clean timeout reached
            return
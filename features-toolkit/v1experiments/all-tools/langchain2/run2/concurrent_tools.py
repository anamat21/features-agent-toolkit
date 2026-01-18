"""Module for handling concurrent execution of tools with streaming results."""
import asyncio
from typing import Any, AsyncIterator, Optional, Sequence, TypeVar

from langchain.callbacks.streaming_aiter import AsyncIteratorCallbackHandler
from langchain.schema.runnable import RunnableConfig
from langchain.tools import BaseTool

T = TypeVar("T")

class ConcurrentToolStreamer:
    """Class for streaming results from multiple tools concurrently."""
    
    def __init__(
        self,
        tools: Sequence[BaseTool],
        stop_on_first_result: bool = False,
        raise_on_errors: bool = True,
    ):
        """Initialize the concurrent tool streamer.
        
        Args:
            tools: List of tools to execute concurrently
            stop_on_first_result: Whether to stop all tools when first result is received
            raise_on_errors: Whether to raise exceptions from failed tools
        """
        self.tools = tools
        self.stop_on_first_result = stop_on_first_result
        self.raise_on_errors = raise_on_errors

    async def _stream_tool(
        self,
        tool: BaseTool,
        input_data: Any,
        config: Optional[RunnableConfig] = None,
    ) -> AsyncIterator[Any]:
        """Stream results from a single tool."""
        callback = AsyncIteratorCallbackHandler()
        config = config or {}
        config["callbacks"] = config.get("callbacks", []) + [callback]
        
        try:
            # Start tool execution
            task = asyncio.create_task(tool.ainvoke(input_data, config=config))
            
            # Stream intermediate results
            async for token in callback.aiter():
                yield token
                
            # Get final result
            final_result = await task
            yield final_result
            
        except Exception as e:
            if self.raise_on_errors:
                raise
            yield {"error": str(e), "tool": tool.name}

    async def astream(
        self,
        input_data: Any,
        config: Optional[RunnableConfig] = None,
    ) -> AsyncIterator[Any]:
        """Stream results from all tools concurrently.
        
        Args:
            input_data: Input to pass to each tool
            config: Optional configuration for tool execution
            
        Yields:
            Results from tools as they become available
        """
        # Create tasks for all tools
        tasks = [
            asyncio.create_task(self._stream_tool(tool, input_data, config))
            for tool in self.tools
        ]
        
        try:
            # Process results as they arrive
            for coro in asyncio.as_completed([t.__anext__() for t in tasks]):
                result = await coro
                yield result
                
                if self.stop_on_first_result:
                    # Cancel remaining tasks if early stopping is enabled
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    break
            
            # Continue streaming remaining results if not stopped
            if not self.stop_on_first_result:
                for task in tasks:
                    try:
                        async for result in task:
                            yield result
                    except StopAsyncIteration:
                        continue
                        
        finally:
            # Ensure all tasks are cleaned up
            for task in tasks:
                if not task.done():
                    task.cancel()
                    
        await asyncio.gather(*tasks, return_exceptions=True)
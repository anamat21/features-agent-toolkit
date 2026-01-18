"""Utility for concurrent tool execution with early output streaming."""
import asyncio
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple, TypeVar, Union
from concurrent.futures import ThreadPoolExecutor

from langchain.tools.base import BaseTool
from langchain.callbacks.manager import CallbackManagerForToolRun

T = TypeVar('T')

class ConcurrentToolExecutor:
    """Executes multiple tools concurrently and streams results as they become available."""
    
    def __init__(self, tools: List[BaseTool]):
        """Initialize with a list of tools to execute concurrently.
        
        Args:
            tools: List of BaseTool instances to execute
        """
        self.tools = tools
        self._executor = ThreadPoolExecutor()

    async def arun_concurrent(
        self,
        inputs: Union[str, Dict[str, Any]],
        callbacks: Optional[CallbackManagerForToolRun] = None,
    ) -> AsyncIterator[Tuple[str, Any]]:
        """Run tools concurrently and stream results as they complete.
        
        Args:
            inputs: Input for the tools - either a string or dict of inputs
            callbacks: Optional callback manager for tool execution
            
        Yields:
            Tuples of (tool_name, tool_output) as results become available
        """
        async def _run_tool(tool: BaseTool, tool_input: Any) -> Tuple[str, Any]:
            # Run the tool in a thread pool to prevent blocking
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                self._executor,
                lambda: tool.run(
                    tool_input,
                    callbacks=callbacks,
                )
            )
            return tool.name, result

        # Create tasks for all tools
        tasks = []
        for tool in self.tools:
            tool_input = inputs[tool.name] if isinstance(inputs, dict) else inputs
            tasks.append(_run_tool(tool, tool_input))

        # Use as_completed to yield results as they arrive
        for coro in asyncio.as_completed(tasks):
            result = await coro
            yield result

    async def arun_with_timeout(
        self,
        inputs: Union[str, Dict[str, Any]],
        timeout: float,
        callbacks: Optional[CallbackManagerForToolRun] = None,
    ) -> AsyncIterator[Tuple[str, Any]]:
        """Run tools concurrently with a timeout, yielding early results.
        
        Args:
            inputs: Input for the tools - either a string or dict of inputs
            timeout: Maximum time to wait for results in seconds
            callbacks: Optional callback manager for tool execution
            
        Yields:
            Tuples of (tool_name, tool_output) for tools that complete within timeout
        """
        try:
            async with asyncio.timeout(timeout):
                async for result in self.arun_concurrent(inputs, callbacks):
                    yield result
        except asyncio.TimeoutError:
            # Stop execution but return any results we got
            self._executor.shutdown(wait=False)
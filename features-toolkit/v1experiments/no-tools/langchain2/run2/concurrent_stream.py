"""Tool for executing multiple tools concurrently and streaming results."""
import asyncio
from typing import Any, AsyncIterator, Dict, Optional, Sequence

from langchain.callbacks.manager import AsyncCallbackManagerForToolRun
from langchain.tools.base import BaseTool
from langchain.schema.runnable import RunnableConfig

class ConcurrentToolStream:
    """Class for executing multiple tools concurrently and streaming results."""
    
    def __init__(self, tools: Sequence[BaseTool]):
        """Initialize with a sequence of tools to execute concurrently.
        
        Args:
            tools: Sequence of BaseTool instances to execute
        """
        self.tools = tools

    async def _execute_tool(
        self,
        tool: BaseTool,
        input_str: str,
        config: Optional[RunnableConfig] = None,
        callbacks: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> AsyncIterator[Any]:
        """Execute a single tool and stream its results."""
        try:
            if hasattr(tool, "astream"):
                async for chunk in tool.astream(input_str, config=config, callbacks=callbacks):
                    yield {"tool": tool.name, "output": chunk}
            else:
                # For non-streaming tools, execute and yield complete result
                result = await tool.arun(input_str, callbacks=callbacks)
                yield {"tool": tool.name, "output": result}
        except (asyncio.TimeoutError, ValueError, RuntimeError) as e:
            yield {"tool": tool.name, "error": str(e)}

    async def astream(
        self,
        input_str: str,
        config: Optional[RunnableConfig] = None,
        callbacks: Optional[AsyncCallbackManagerForToolRun] = None,
        early_stopping: bool = True,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream results from multiple tools concurrently.
        
        Args:
            input_str: Input string to pass to each tool
            config: Optional configuration for tools
            callbacks: Optional callback manager
            early_stopping: If True, stop other tools once first result arrives
            
        Yields:
            Dictionary containing tool name and its output/error
        """
        # Create tasks for all tools
        tasks = [
            asyncio.create_task(
                self._execute_tool(tool, input_str, config, callbacks).__aiter__().__anext__()
            )
            for tool in self.tools
        ]
        
        try:
            # Wait for first result if early stopping enabled
            if early_stopping:
                done, pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
                # Cancel pending tasks
                for task in pending:
                    task.cancel()
                
                # Yield completed results
                for completed_task in done:
                    yield await completed_task
            
            # Otherwise wait for all results
            else:
                for completed_task in asyncio.as_completed(tasks):
                    yield await completed_task
                    
        finally:
            # Clean up any remaining tasks
            for task in tasks:
                if not task.done():
                    task.cancel()

    def stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[Dict[str, Any]]:
        """Synchronous interface to stream results."""
        return self.astream(*args, **kwargs)
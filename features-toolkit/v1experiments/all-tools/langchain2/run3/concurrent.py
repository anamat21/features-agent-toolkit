"""Concurrent execution pattern for runnables with early streaming capability."""
from typing import Any, AsyncIterable, List, Optional
import asyncio
from concurrent.futures import CancelledError

from langchain.schema.runnable.base import Runnable
from langchain.schema.runnable.utils import gather_with_concurrency
from langchain.schema.output import Generation

class ConcurrentRunnable(Runnable):
    """A runnable that executes multiple tools concurrently and streams results."""
    
    def __init__(
        self,
        tools: List[Runnable],
        max_concurrent: Optional[int] = None,
        *,
        early_stopping: bool = True,
    ) -> None:
        """Initialize concurrent runnable.
        
        Args:
            tools: List of tools to run concurrently
            max_concurrent: Maximum number of concurrent executions (None for unlimited)
            early_stopping: Whether to stop after first successful result
        """
        self.tools = tools
        self.max_concurrent = max_concurrent
        self.early_stopping = early_stopping

    async def ainvoke(
        self, input: Any, config: Optional[dict] = None, **kwargs: Any
    ) -> AsyncIterable[Generation]:
        """Asynchronously invoke tools and stream results.
        
        Args:
            input: Input to pass to tools
            config: Configuration for execution
            **kwargs: Additional keyword arguments

        Yields:
            Streaming results from tools as they complete
        """
        tasks = []
        for tool in self.tools:
            task = asyncio.create_task(tool.ainvoke(input, config, **kwargs))
            tasks.append(task)

        try:
            async for result in gather_with_concurrency(
                self.max_concurrent or len(self.tools), *tasks
            ):
                yield result
                if self.early_stopping and result.is_successful:
                    # Cancel remaining tasks
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    break
                    
        except CancelledError:
            # Handle cancellation gracefully
            for task in tasks:
                if not task.done():
                    task.cancel()
            raise

    def stream(
        self,
        input: Any,
        config: Optional[dict] = None,
        **kwargs: Any
    ) -> AsyncIterable[Generation]:
        """Stream results from concurrent execution.
        
        This is a convenience wrapper around ainvoke.
        """
        return self.ainvoke(input, config, **kwargs)
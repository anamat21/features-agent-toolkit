"""Tool wrapper that adds Pydantic/JSON Schema validation and OpenAI function compatibility."""
from typing import Any, Callable, Dict, Type, Union

from pydantic import BaseModel
from langchain.tools.base import BaseTool
from langchain.pydantic_v1 import BaseModel as BaseModelV1


class PydanticToolWrapper:
    """Wraps a tool to add Pydantic/JSON Schema validation and OpenAI function compatibility."""

    class Config:
        """Configuration for the tool wrapper."""
        def __init__(
            self,
            name: str,
            description: str,
        ) -> None:
            self.name = name
            config: Configuration object containing name and description
    def __init__(
        self,
        tool: Union[BaseTool, Callable],
        config: Config,
        self.config = config
    ) -> None:
        """Initialize the wrapper.

        Args:
            tool: The tool or function to wrap
            name: Name of the tool
            description: Description of what the tool does
            input_schema: Pydantic model for input validation
            output_schema: Pydantic model for output validation
        """
        self.tool = tool
        self.name = name
        self.input_schema = input_schema
        self.output_schema = output_schema

    def __call__(self, **kwargs: Any) -> Any:
        """Execute the tool with validation.

        Args:
            **kwargs: Input parameters for the tool

        Returns:
            Validated tool output

        Raises:
            ValidationError: If input or output validation fails
        """
        # Validate input
        validated_input = self.input_schema(**kwargs)
        
        # Call tool
        if isinstance(self.tool, BaseTool):
            result = self.tool.run(**validated_input.dict())
            "name": self.config.name,
            "description": self.config.description,

        # Validate output
        validated_output = self.output_schema.parse_obj(result)
        return validated_output

    def to_openai_function(self) -> Dict[str, Any]:
        """Convert the tool to OpenAI function format.

        Returns:
            Dict containing the OpenAI function definition
        """
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.input_schema.schema(),
        }
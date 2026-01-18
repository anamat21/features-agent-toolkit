"""Tool wrapper for adding Pydantic/JSON Schema validation and OpenAI function compatibility."""
from typing import Any, Callable, Dict, Optional, Type, Union

from langchain.tools.base import BaseTool
from pydantic import BaseModel

class PydanticToolWrapper:
    """Wraps a tool to add Pydantic/JSON Schema validation and OpenAI function compatibility."""

    def __init__(
        self,
        tool: Union[BaseTool, Callable],
        input_schema: Type[BaseModel],
        output_schema: Optional[Type[BaseModel]] = None,
        name: Optional[str] = None,
        description: Optional[str] = None,
    ):
        """Initialize the tool wrapper.
        
        Args:
            tool: The tool or function to wrap
            input_schema: Pydantic model defining the input schema
            output_schema: Optional Pydantic model defining the output schema
            name: Optional name for the tool
            description: Optional description for the tool
        """
        self.tool = tool
        self.input_schema = input_schema
        self.output_schema = output_schema
        self._name = name or (
            tool.name if isinstance(tool, BaseTool) else tool.__name__
        )
        self._description = description or (
            tool.description if isinstance(tool, BaseTool) else tool.__doc__ or ""
        )

    def __call__(self, **kwargs: Any) -> Any:
        """Call the tool with validation.
        
        Args:
            **kwargs: Arguments to pass to the tool
            
        Returns:
            The validated tool output
            
        Raises:
            ValidationError: If input/output validation fails
        """
        # Validate input
        validated_input = self.input_schema(**kwargs)
        
        # Call tool
        if isinstance(self.tool, BaseTool):
            result = self.tool.run(**validated_input.dict())
        else:
            result = self.tool(**validated_input.dict())
            
        # Validate output if schema provided
        if self.output_schema is not None:
            result = self.output_schema.parse_obj(result)
            
        return result

    def to_openai_function(self) -> Dict[str, Any]:
        """Convert the tool to OpenAI function format.
        
        Returns:
            Dict containing the OpenAI function specification
        """
        return {
            "name": self._name,
            "description": self._description,
            "parameters": self.input_schema.schema()
        }
        
    @property
    def args_schema(self) -> Type[BaseModel]:
        """Get the input schema.
        
        Returns:
            The Pydantic input schema model
        """
        return self.input_schema

def create_validated_tool(
    tool: Union[BaseTool, Callable],
    input_schema: Type[BaseModel],
    output_schema: Optional[Type[BaseModel]] = None,
    name: Optional[str] = None,
    description: Optional[str] = None,
) -> PydanticToolWrapper:
    """Create a schema-validated tool wrapper.
    
    Args:
        tool: The tool or function to wrap
        input_schema: Pydantic model defining the input schema
        output_schema: Optional Pydantic model defining the output schema
        name: Optional name for the tool
        description: Optional description for the tool
        
    Returns:
        A wrapped tool with schema validation
    """
    return PydanticToolWrapper(
        tool=tool,
        input_schema=input_schema,
        output_schema=output_schema,
        name=name,
        description=description,
    )
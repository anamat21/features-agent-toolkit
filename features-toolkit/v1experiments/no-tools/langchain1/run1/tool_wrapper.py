"""Tool wrapper that adds Pydantic validation and OpenAI function compatibility."""
from typing import Any, Callable, Optional, Type, Union
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_pydantic_to_openai_function
class ToolConfig(BaseModel):
    """Configuration for ValidatedToolWrapper."""
    
    name: Optional[str] = Field(None, description="Name of the tool")
    description: Optional[str] = Field(None, description="Description of the tool")
    output_schema: Optional[Type[BaseModel]] = Field(None, description="Optional Pydantic model for output validation")


class ValidatedToolWrapper:
    """Wrapper that adds Pydantic/JSON Schema validation and OpenAI function compatibility to tools."""
    
    def __init__(
        self,
        tool: Union[BaseTool, Callable],
        input_schema: Type[BaseModel],
        config: Optional[ToolConfig] = None,
    ):
        """Initialize the tool wrapper.
        
        Args:
            tool: The tool or function to wrap
            input_schema: Pydantic model defining the input schema
            config: Optional configuration for the tool
        """
        config = config or ToolConfig()
        
        self.tool = tool
        self.input_schema = input_schema
        self.output_schema = config.output_schema
        
        # Determine name from config, tool, or callable
        self.name = (
            config.name or 
            getattr(tool, "name", None) or 
            (tool.__name__ if callable(tool) else None)
        )
        
        # Determine description from config, schema, or tool
        self.description = (
            config.description or 
            input_schema.__doc__ or 
            getattr(tool, "description", None)
        )
        
        if not self.name:
            raise ValueError("Tool must have a name. Provide one explicitly or use a named function/tool.")
            
        if not self.description:
            raise ValueError("Tool must have a description. Provide one explicitly or add docstring to input schema.")

    def __call__(self, **kwargs: Any) -> Any:
        """Execute the tool with input validation."""
        # Validate inputs
        validated_inputs = self.input_schema(**kwargs)
        
        # Execute tool
        if isinstance(self.tool, BaseTool):
            result = self.tool.run(validated_inputs.dict())
        else:
            result = self.tool(**validated_inputs.dict())
            
        # Validate output if schema provided
        if self.output_schema is not None:
            result = self.output_schema(**result if isinstance(result, dict) else {"result": result})
            
        return result
    
    def to_openai_function(self) -> dict:
        """Convert the tool to OpenAI function format."""
        return convert_pydantic_to_openai_function(
            name=self.name,
            description=self.description,
            model=self.input_schema
        )
    
    def to_openai_tool(self) -> dict:
        """Convert the tool to OpenAI tool format."""
        function_dict = self.to_openai_function()
        return {
            "type": "function",
            "function": function_dict
        }
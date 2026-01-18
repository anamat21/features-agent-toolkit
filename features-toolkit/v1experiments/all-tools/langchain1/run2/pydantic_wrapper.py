"""Tool wrapper that adds Pydantic validation and OpenAI function compatibility."""
from typing import Type, Dict

from pydantic import BaseModel
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_pydantic_to_openai_function

class PydanticToolWrapper:
    """Wraps a tool with Pydantic models for input/output validation and OpenAI function compatibility."""
    
    def __init__(
        self,
        tool: BaseTool,
        input_schema: Type[BaseModel]
    ):
        """Initialize the wrapper with required arguments.
        
        Note:
            Tool name and description are inherited from the base tool.
        
            tool: The base tool to wrap
            input_schema: Pydantic model for input validation
            output_schema: Optional Pydantic model for output validation
            name: Optional custom name for the tool
            description: Optional custom description for the tool
        """
        # Initialize core attributes
        self.name = tool.name
        self.description = tool.description
        self.name = name or tool.name
        self.description = description or tool.description
        
            input_schema, name=self.name, description=self.description)
            description=self.description
            input_schema, name=self.name, description=self.description)
            
    def run(self, **kwargs: Dict) -> Dict:
        """Run the tool with input validation.
        
        Args:
            **kwargs: Input parameters to validate and pass to tool
            
        Returns:
            Dict: The tool's output
            
        Raises:
            ValidationError: If input validation fails
        """
        # Validate input
        validated_input = self.input_schema(**kwargs)
        return self.tool.run(**validated_input.dict())
    
    def get_openai_function(self) -> Dict:
        """Get the OpenAI function schema for this tool."""
        return self.openai_schema
    
    def __call__(self, **kwargs: Any) -> Any:
        """Run the tool with input validation."""
        # Validate input
        validated_input = self.input_schema(**kwargs)
        
        # Run tool
        result = self.tool.run(**validated_input.dict())
        
        # Validate output if schema provided
        if self.output_schema is not None:
            result = self.output_schema.parse_obj(result)
            return result.dict()
        
        return result
    
    def as_openai_function(self) -> Dict[str, Any]:
        """Get the OpenAI function schema for this tool."""
        return self.openai_schema

    @property
    def args_schema(self) -> Type[BaseModel]:
        """Get the Pydantic model for the tool's input arguments."""
        return self.input_schema
"""Tool wrapper supporting Pydantic validation and OpenAI function compatibility."""
from typing import Any, Callable, Optional, Type, TypeVar, Union, Dict, List
from pydantic import BaseModel, create_model
from langchain_core.utils.function_calling import (
    convert_pydantic_to_openai_function,
    convert_pydantic_to_openai_tool,
)

T = TypeVar('T', bound=BaseModel)

class ToolWrapper:
    """A wrapper for tools that adds Pydantic validation and OpenAI function compatibility."""

    def __init__(
        self,
        func: Callable,
        name: str,
        description: str,
        input_schema: Type[BaseModel],
        output_schema: Optional[Type[BaseModel]] = None,
    ):
        """Initialize the tool wrapper.
        
        Args:
            func: The function to wrap
            name: The name of the tool
            description: Description of what the tool does
            input_schema: Pydantic model defining the input schema
            output_schema: Optional Pydantic model defining the output schema
        """
        self.func = func
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self.output_schema = output_schema

    def __call__(self, **kwargs: Any) -> Any:
        """Execute the tool with input validation."""
        # Validate inputs
        validated_inputs = self.input_schema(**kwargs)
        
        # Execute the function
        result = self.func(**validated_inputs.dict())
        
        # Validate output if schema provided
        if self.output_schema is not None:
            result = self.output_schema(**result if isinstance(result, dict) else {"result": result})
        
        return result

    def to_openai_function(self) -> Dict[str, Any]:
        """Convert the tool to OpenAI function format."""
        return convert_pydantic_to_openai_function(
            func_name=self.name,
            pydantic_model=self.input_schema,
            description=self.description
        )

    def to_openai_tool(self) -> Dict[str, Any]:
        """Convert the tool to OpenAI tool format."""
        return convert_pydantic_to_openai_tool(
            tool_name=self.name,
            pydantic_model=self.input_schema,
            description=self.description
        )

# Example usage:
'''
from pydantic import BaseModel, Field

class CalculatorInput(BaseModel):
    x: float = Field(..., description="First number")
    y: float = Field(..., description="Second number")

class CalculatorOutput(BaseModel):
    result: float = Field(..., description="Result of the calculation")

def add(x: float, y: float) -> dict:
    return {"result": x + y}

calculator_tool = ToolWrapper(
    func=add,
    name="calculator",
    description="Add two numbers together",
    input_schema=CalculatorInput,
    output_schema=CalculatorOutput
)

# Use the tool
result = calculator_tool(x=1, y=2)
print(result)  # CalculatorOutput(result=3)

# Get OpenAI function format
openai_function = calculator_tool.to_openai_function()
'''"""Tool wrapper supporting Pydantic validation and OpenAI function compatibility."""
from typing import Any, Callable, Optional, Type, TypeVar, Dict
from pydantic import BaseModel

T = TypeVar('T', bound=BaseModel)

class ToolWrapper:
    """A wrapper for tools that adds Pydantic validation and OpenAI function compatibility."""

    def __init__(
        self,
        func: Callable,
        name: str,
        description: str,
        input_schema: Type[BaseModel],
        output_schema: Optional[Type[BaseModel]] = None,
    ) -> None:
        """Initialize the tool wrapper.
        
        Args:
            func: The function to wrap
            name: The name of the tool
            description: Description of what the tool does
            input_schema: Pydantic model defining the input schema
            output_schema: Optional Pydantic model defining the output schema
        """
        self.func = func
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self.output_schema = output_schema

    def __call__(self, **kwargs: Any) -> Any:
        """Execute the tool with input validation."""
        # Validate inputs
        validated_inputs = self.input_schema(**kwargs)
        
        # Execute the function
        result = self.func(**validated_inputs.dict())
        
        # Validate output if schema provided
        if self.output_schema is not None:
            result = self.output_schema(**result if isinstance(result, dict) else {"result": result})
        
        return result

    def to_openai_function(self) -> Dict[str, Any]:
        """Convert the tool to OpenAI function format."""
        from langchain_core.utils.function_calling import convert_pydantic_to_openai_function
        
        return convert_pydantic_to_openai_function(
            func_name=self.name,
            pydantic_model=self.input_schema,
            description=self.description
        )

    def to_openai_tool(self) -> Dict[str, Any]:
        """Convert the tool to OpenAI tool format."""
        # Create the OpenAI tool format manually since the core function has different parameters
        parameters = self.input_schema.schema()
        
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters
            }
        }

# Example usage:
'''
from pydantic import BaseModel, Field

class CalculatorInput(BaseModel):
    x: float = Field(..., description="First number")
    y: float = Field(..., description="Second number")

class CalculatorOutput(BaseModel):
    result: float = Field(..., description="Result of the calculation")

def add(x: float, y: float) -> dict:
    return {"result": x + y}

calculator_tool = ToolWrapper(
    func=add,
    name="calculator",
    description="Add two numbers together",
    input_schema=CalculatorInput,
    output_schema=CalculatorOutput
)

# Use the tool
result = calculator_tool(x=1, y=2)
print(result)  # CalculatorOutput(result=3)

# Get OpenAI function format
openai_function = calculator_tool.to_openai_function()
'''
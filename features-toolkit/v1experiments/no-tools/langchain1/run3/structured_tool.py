"""Tool wrapper that adds Pydantic/JSON Schema validation and OpenAI function compatibility."""
from typing import Any, Callable, Dict, Optional, Type, Union
from pydantic import BaseModel, create_model
from langchain.tools.base import BaseTool
from langchain.schema.messages import BaseMessage

class StructuredTool(BaseTool):
    """Tool that supports Pydantic/JSON Schema input/output validation and OpenAI function calls."""
    
    input_schema: Type[BaseModel]
    output_schema: Optional[Type[BaseModel]] = None
    
    def __init__(
        self,
        name: str,
        description: str,
        func: Callable,
        input_schema: Type[BaseModel],
        output_schema: Optional[Type[BaseModel]] = None,
    ) -> None:
        """Initialize structured tool.
        
        Args:
            name: The name of the tool
            description: Description of what the tool does
            func: The function that implements the tool's functionality
            input_schema: Pydantic model for input validation
            output_schema: Optional Pydantic model for output validation
        """
        super().__init__(name=name, description=description)
        self._func = func
        self.input_schema = input_schema
        self.output_schema = output_schema

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        """Run the tool with input validation and output validation if configured."""
        # Validate input
        validated_input = self.input_schema(**kwargs)
        result = self._func(**validated_input.dict())
        
        # Validate output if schema provided
        if self.output_schema is not None:
            result = self.output_schema(**result).dict()
        return result

    def to_openai_function(self) -> Dict[str, Any]:
        """Convert the tool to an OpenAI function specification."""
        schema = self.input_schema.schema()
        return {
            "name": self.name,
            "description": self.description,
            "parameters": schema
        }

    @classmethod
    def from_function(
        cls,
        func: Callable,
        name: Optional[str] = None,
        description: Optional[str] = None,
        input_schema: Optional[Type[BaseModel]] = None,
        output_schema: Optional[Type[BaseModel]] = None,
    ) -> "StructuredTool":
        """Create a StructuredTool from a function.
        
        Args:
            func: Function to create tool from
            name: Optional name, defaults to function name
            description: Optional description
            input_schema: Optional Pydantic model for input validation
            output_schema: Optional Pydantic model for output validation
        """
        name = name or func.__name__
        description = description or func.__doc__ or f"Tool that calls {name}"
        
        # If no input schema provided, create one from function signature
        if input_schema is None:
            import inspect
            sig = inspect.signature(func)
            fields = {
                name: (param.annotation, ... if param.default == param.empty else param.default)
                for name, param in sig.parameters.items()
            }
            input_schema = create_model(f"{name}Input", **fields)
        
        return cls(
            name=name,
            description=description,
            func=func,
            input_schema=input_schema,
            output_schema=output_schema,
        )"""Tool wrapper that adds Pydantic/JSON Schema validation and OpenAI function compatibility."""
from typing import Any, Callable, Dict, Optional, Type
from pydantic import BaseModel, create_model

from langchain.tools.base import BaseTool

class ToolConfig(BaseModel):
    """Configuration for structured tool."""
    name: str
    description: str
    func: Callable
    input_schema: Type[BaseModel]
    output_schema: Optional[Type[BaseModel]] = None

class StructuredTool(BaseTool):
    """Tool that supports Pydantic/JSON Schema input/output validation and OpenAI function calls."""
    
    input_schema: Type[BaseModel]
    output_schema: Optional[Type[BaseModel]] = None
    
    def __init__(self, config: ToolConfig) -> None:
        """Initialize structured tool.
        
        Args:
            config: Tool configuration including name, description, function and schemas
        """
        super().__init__(name=config.name, description=config.description)
        self._func = config.func
        self.input_schema = config.input_schema
        self.output_schema = config.output_schema

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        """Run the tool with input validation and output validation if configured."""
        # Validate input
        validated_input = self.input_schema(**kwargs)
        result = self._func(**validated_input.dict())
        
        # Validate output if schema provided
        if self.output_schema is not None:
            result = self.output_schema(**result).dict()
        return result

    def to_openai_function(self) -> Dict[str, Any]:
        """Convert the tool to an OpenAI function specification."""
        schema = self.input_schema.schema()
        return {
            "name": self.name,
            "description": self.description,
            "parameters": schema
        }

    @classmethod
    def from_function(
        cls,
        func: Callable,
        name: Optional[str] = None,
        description: Optional[str] = None,
        input_schema: Optional[Type[BaseModel]] = None,
        output_schema: Optional[Type[BaseModel]] = None,
    ) -> "StructuredTool":
        """Create a StructuredTool from a function.
        
        Args:
            func: Function to create tool from
            name: Optional name, defaults to function name
            description: Optional description
            input_schema: Optional Pydantic model for input validation
            output_schema: Optional Pydantic model for output validation
        """
        name = name or func.__name__
        description = description or func.__doc__ or f"Tool that calls {name}"
        
        # If no input schema provided, create one from function signature
        if input_schema is None:
            import inspect
            sig = inspect.signature(func)
            fields = {
                name: (param.annotation, ... if param.default == param.empty else param.default)
                for name, param in sig.parameters.items()
            }
            input_schema = create_model(f"{name}Input", **fields)
        
        config = ToolConfig(
            name=name,
            description=description,
            func=func,
            input_schema=input_schema,
            output_schema=output_schema,
        )
        return cls(config=config)"""Tool wrapper that adds Pydantic/JSON Schema validation and OpenAI function compatibility."""
from typing import Any, Callable, Dict, Optional, Type
from dataclasses import dataclass
from pydantic import BaseModel, create_model

from langchain.tools.base import BaseTool

class ToolConfig(BaseModel):
    """Configuration for structured tool."""
    name: str
    description: str
    func: Callable
    input_schema: Type[BaseModel]
    output_schema: Optional[Type[BaseModel]] = None

@dataclass
class FunctionConfig:
    """Configuration for creating a tool from a function."""
    func: Callable
    name: Optional[str] = None
    description: Optional[str] = None
    input_schema: Optional[Type[BaseModel]] = None
    output_schema: Optional[Type[BaseModel]] = None

class StructuredTool(BaseTool):
    """Tool that supports Pydantic/JSON Schema input/output validation and OpenAI function calls."""
    
    input_schema: Type[BaseModel]
    output_schema: Optional[Type[BaseModel]] = None
    
    def __init__(self, config: ToolConfig) -> None:
        """Initialize structured tool.
        
        Args:
            config: Tool configuration including name, description, function and schemas
        """
        super().__init__(name=config.name, description=config.description)
        self._func = config.func
        self.input_schema = config.input_schema
        self.output_schema = config.output_schema

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        """Run the tool with input validation and output validation if configured."""
        # Validate input
        validated_input = self.input_schema(**kwargs)
        result = self._func(**validated_input.dict())
        
        # Validate output if schema provided
        if self.output_schema is not None:
            result = self.output_schema(**result).dict()
        return result

    def to_openai_function(self) -> Dict[str, Any]:
        """Convert the tool to an OpenAI function specification."""
        schema = self.input_schema.schema()
        return {
            "name": self.name,
            "description": self.description,
            "parameters": schema
        }

    @classmethod
    def from_function(cls, config: FunctionConfig) -> "StructuredTool":
        """Create a StructuredTool from a function configuration.
        
        Args:
            config: Configuration for creating tool from function
        """
        name = config.name or config.func.__name__
        description = config.description or config.func.__doc__ or f"Tool that calls {name}"
        
        # If no input schema provided, create one from function signature
        input_schema = config.input_schema
        if input_schema is None:
            import inspect
            sig = inspect.signature(config.func)
            fields = {
                name: (param.annotation, ... if param.default == param.empty else param.default)
                for name, param in sig.parameters.items()
            }
            input_schema = create_model(f"{name}Input", **fields)
        
        tool_config = ToolConfig(
            name=name,
            description=description,
            func=config.func,
            input_schema=input_schema,
            output_schema=config.output_schema,
        )
        return cls(config=tool_config)
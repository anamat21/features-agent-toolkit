"""Module for handling inherited members in autodoc."""

from typing import Any, List, Union


def parse_inherited_members_option(arg: Any) -> Union[List[str], str]:
    """Parse the :inherited-members: option.

    The option can accept:
    - True/None: document all inherited members (default behavior)
    - A string: name of a single base class to include members from
    - A comma-separated string: names of base classes to include members from
    - A list/tuple: names of base classes to include members from

    Args:
        arg: The :inherited-members: option value

    Returns:
        Either a string (for single class) or list of strings (multiple classes)
    """
    if arg in (None, True):
        return 'object'
    elif isinstance(arg, str):
        # Support comma-separated list of classes
        if ',' in arg:
            return [x.strip() for x in arg.split(',')]
        return arg
    elif isinstance(arg, (list, tuple)):
        # Support list of classes
        return list(arg)
    else:
        return str(arg)


def check_inherited_member(member_name: str, obj: Any, class_obj: Any,
                         allowed_bases: Union[str, List[str]]) -> bool:
    """Check if a member should be included based on inheritance rules.

    Args:
        member_name: Name of the member being checked
        obj: The member object
        class_obj: The class containing the member
        allowed_bases: Base classes to include members from

    Returns:
        True if member should be included, False otherwise
    """
    if not hasattr(class_obj, '__mro__'):
        return False

    for cls in class_obj.__mro__:
        if isinstance(allowed_bases, list):
            # Check against list of allowed base classes
            if cls.__name__ in allowed_bases and cls != class_obj:
                return True
            elif member_name in cls.__dict__:
                return False
        else:
            # Single base class
            if cls.__name__ == allowed_bases and cls != class_obj:
                return True
            elif member_name in cls.__dict__:
                return False
        
        # Check annotations and special cases
        if member_name in getattr(cls, '__annotations__', {}):
            return False

    return False
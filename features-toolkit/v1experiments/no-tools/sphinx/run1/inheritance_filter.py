"""
Module for handling inheritance filtering in autodoc.
"""
from typing import Any, List, Optional, Set, Type, Union
from sphinx.ext.autodoc import ClassDocumenter, bool_option
from sphinx.util import logging

logger = logging.getLogger(__name__)

def parse_inherited_members_option(arg: Any) -> Union[bool, List[str]]:
    """Parse the :inherited-members: option.

    The option can be either:
    - True/False: document all/no inherited members
    - A string: comma-separated list of fully qualified class names to ignore
    """
    if isinstance(arg, bool):
        return arg
    elif isinstance(arg, str):
        return [name.strip() for name in arg.split(',')]
    return True

def should_skip_base_class(base: Type, ignored_bases: List[str]) -> bool:
    """Check if a base class should be skipped based on ignored_bases list."""
    base_qualname = f"{base.__module__}.{base.__qualname__}"
    return any(base_qualname == ignored for ignored in ignored_bases)

class InheritanceFilterMixin:
    """Mixin class to filter inherited members based on base classes."""

    def get_object_members(self, want_all: bool):
        """Get members while filtering based on ignored base classes."""
        show_inherited = self.options.inherited_members
        
        # Handle the case where inherited_members is a list of classes to ignore
        if isinstance(show_inherited, list):
            ignored_bases = show_inherited
            members = super().get_object_members(want_all)[1]
            filtered_members = []
            
            for member in members:
                # Skip if member comes from an ignored base class
                member_class = getattr(member, 'class_', None)
                if member_class:
                    skip = False
                    for base in member_class.__mro__[1:]:  # Skip the class itself
                        if should_skip_base_class(base, ignored_bases):
                            skip = True
                            break
                    if not skip:
                        filtered_members.append(member)
                else:
                    filtered_members.append(member)
                    
            return False, filtered_members
            
        # Default behavior
        return super().get_object_members(want_all)

# Update ClassDocumenter
ClassDocumenter.option_spec['inherited-members'] = parse_inherited_members_option
ClassDocumenter.__bases__ = (InheritanceFilterMixin,) + ClassDocumenter.__bases__
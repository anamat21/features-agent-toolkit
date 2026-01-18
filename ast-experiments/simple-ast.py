from typing import Generator
from tree_sitter import Language, Parser, Tree, Node
import tree_sitter_python as tspython

import os

# make directory tree
class TreeNode:
    def __init__(self, nodeType, nodeName):
        self.nodeType = nodeType
        self.nodeName = nodeName
        self.children = []

    def add_child(self, child):
        self.children.append(child)

    def remove_child(self, child):
        self.children.remove(child)

    def traverse(self):
        nodes = [self]
        while nodes:
            current = nodes.pop(0)
            # print(current.nodeName, end="\n")
            # print(current.children)
            nodes.extend(current.children)

    def __str__(self, level=0):
        ret = "  " * level + str(self.nodeName) + "\n"
        for child in self.children:
            ret += child.__str__(level + 1)
        return ret

def add_to_tree(directory):
  """Lists all files and folders in a given directory.

  Args:
    directory: The path to the directory.
  """
  newNode = TreeNode("directory", directory)

  try:
    items = os.listdir(directory)
    for item in items:
      full_path = os.path.join(directory, item)

      if not os.path.isfile(full_path):
          newChild = add_to_tree(full_path)
      else:
          newChild = TreeNode("file", full_path)

      newNode.add_child(newChild)

  except FileNotFoundError:
    print(f"Error: Directory '{directory}' not found.")
  except PermissionError:
      print(f"Error: Permission denied to access '{directory}'.")
  except Exception as e:
      print(f"An unexpected error occurred: {e}")

  return newNode
      
# Example usage:
directory_path = "../langgraph_repo/libs" # Replace with the actual path
root = add_to_tree(directory_path)

root.traverse()
#print(root)

lines = []
with open("./example.py") as file:
    for line in file: 
        lines.append(line)

src_lines = lines

def read_callable_point(byte_offset, point):
    row, column = point
    if row >= len(src_lines) or column >= len(src_lines[row]):
        return None
    return src_lines[row][column:].encode("utf8")

PY_LANGUAGE = Language(tspython.language())

parser = Parser(PY_LANGUAGE)

tree = parser.parse(read_callable_point, encoding="utf8")

root_node = tree.root_node

# print(str(root_node))

def traverse_tree(tree: Tree) -> Generator[Node, None, None]:
    cursor = tree.walk()

    visited_children = False
    while True:
        if not visited_children:
            print(cursor.node)
            yield cursor.node
            if not cursor.goto_first_child():
                visited_children = True
        elif cursor.goto_next_sibling():
            visited_children = False
        elif not cursor.goto_parent():
            break


node_names = map(lambda node: node.type, traverse_tree(tree))
print(node_names)

# assert list(node_names) == [
#     "module",
#     "expression_statement",
#     "assignment",
#     "identifier",
#     "=",
#     "integer",
# ]

# print(list(node_names))

# goal: add a new feature to langgraph
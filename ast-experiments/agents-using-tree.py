from typing import Annotated

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
import os

from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent
from langgraph.graph import MessagesState, END
from langgraph.types import Command

from git import Repo
from langchain_text_splitters import Language
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import LanguageParser
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools.retriever import create_retriever_tool

import networkx as nx

from locAgent_build_graph import (
    VALID_EDGE_TYPES, VALID_NODE_TYPES, 
    NODE_TYPE_FILE, NODE_TYPE_CLASS, NODE_TYPE_FUNCTION,
    EDGE_TYPE_CONTAINS, build_graph, visualize_graph, traverse_directory_structure
)

# Warning: This executes code locally, which can be unsafe when not sandboxed
repo_path = "../langgraph_repo"

graph = build_graph(repo_path+"/libs/langgraph/langgraph")

visualize_graph(graph)

for node, data in graph.nodes(data=True):
    print(node)
    
traverse_directory_structure(graph)
# breakpoint()

# Load
loader = GenericLoader.from_filesystem(
    repo_path+"/libs/langgraph/langgraph",
    glob="**/*",
    suffixes=[".py"],
    parser=LanguageParser(language=Language.PYTHON, parser_threshold=500)
)
documents = loader.load()
len(documents)

from langchain_text_splitters import RecursiveCharacterTextSplitter
python_splitter = RecursiveCharacterTextSplitter.from_language(language=Language.PYTHON, 
                                                               chunk_size=2000, 
                                                               chunk_overlap=200)
texts = python_splitter.split_documents(documents)
len(texts)

# Add to vectorDB
vectorstore = Chroma.from_documents(
    documents=texts,
    collection_name="rag-chroma",
    embedding=OpenAIEmbeddings(),
)


retriever = vectorstore.as_retriever()
code_retriever_tool = create_retriever_tool(
    retriever,
    "retrieve_documentation",
    "Search and return code from Langgraph.",
)

@tool
def createFile(file_name: str, file_content: str) -> str:
    """Create a file named file_name with content file_content

    Args:
        file_name: name of file
        file_content: what goes inside file
    """
    f = open("./tests/two-agents/" + file_name, "a")
    f.write(file_content)
    f.close()

    return "file created!"

def make_system_prompt(suffix: str) -> str:
    return (
        "You are a helpful AI assistant, collaborating with other assistants."
        " Use the provided tools to progress towards answering the question."
        " If you are unable to fully answer, that's OK, another assistant with different tools "
        " will help where you left off. Execute what you can to make progress."
        " If you or any of the other assistants have the final answer or deliverable,"
        " prefix your response with FINAL ANSWER so the team knows to stop."
        "You are adding code to langgraph repo."
        f"\n{suffix}"
    )

from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent
from langgraph.graph import MessagesState, END
from langgraph.types import Command


llm = ChatOpenAI() #ChatAnthropic(model="claude-3-5-sonnet-latest")


def get_next_node(last_message: BaseMessage, goto: str):
    if "FINAL ANSWER" in last_message.content:
        # Any agent decided the work is done
        return END
    return goto


# Research agent and node
research_agent = create_react_agent(
    llm,
    tools=[],
    prompt=make_system_prompt(
        "You are a product designer. You design the app and features necessary, based on user message. Don't write any code." 
        "When you finish designing, give design to your coding colleague."
    ),
)


def research_node(
    state: MessagesState,
) -> Command[Literal["code_generator"]]:
    result = research_agent.invoke(state)
    goto = get_next_node(result["messages"][-1], "code_generator")
    # wrap in a human message, as not all providers allow
    # AI message at the last position of the input messages list
    result["messages"][-1] = HumanMessage(
        content=result["messages"][-1].content, name="designer"
    )
    return Command(
        update={
            # share internal message history of research agent with other agents
            "messages": result["messages"],
        },
        goto=goto,
    )


# Chart generator agent and node
# NOTE: THIS PERFORMS ARBITRARY CODE EXECUTION, WHICH CAN BE UNSAFE WHEN NOT SANDBOXED
chart_agent = create_react_agent(
    llm,
    [createFile],
    prompt=make_system_prompt(
        "You can only write code. Your product designer colleague will give you a plan to create a python"
        "application. For every step of the plan, create the files needed, with each file containing the code described in each step."
    ),
)


def chart_node(state: MessagesState) -> Command[Literal[END]]:
    result = chart_agent.invoke(state)
    goto = get_next_node(result["messages"][-1], "designer")
    # wrap in a human message, as not all providers allow
    # AI message at the last position of the input messages list
    result["messages"][-1] = HumanMessage(
        content=result["messages"][-1].content, name="code_generator"
    )
    return Command(
        update={
            # share internal message history of chart agent with other agents
            "messages": result["messages"],
        },
        goto=goto,
    )

from langgraph.graph import StateGraph, START

workflow = StateGraph(MessagesState)
workflow.add_node("designer", research_node)
workflow.add_node("code_generator", chart_node)

workflow.add_edge(START, "designer")
graph = workflow.compile()

from IPython.display import Image, display

try:
    display(Image(graph.get_graph().draw_mermaid_png()))
    png_graph = graph.get_graph().draw_mermaid_png()
    with open("my_graph.png", "wb") as f:
        f.write(png_graph)
except Exception:
    # This requires some extra dependencies and is optional
    pass

events = graph.stream(
    {
        "messages": [
            (
                "user",
                "Make me a python application to play the game snake. "
                "Once you create the files with code, finish.",
            )
        ],
    },
    # Maximum number of steps to take in the graph
    {"recursion_limit": 150},
)
for s in events:
    print(s)
    print("----")
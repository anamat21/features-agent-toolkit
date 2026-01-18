from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.graph import MessagesState
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from IPython.display import Image, display
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools.retriever import create_retriever_tool
from langchain_community.document_loaders import PyPDFLoader

import os
from git import Repo
from langchain_text_splitters import Language
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import LanguageParser

# Clone
repo_path = "langchain_repo"

if not os.path.exists(repo_path):
    repo = Repo.clone_from("https://github.com/langchain-ai/langchain", to_path=repo_path)
else:
    print(f"The directory '{repo_path}' already exists. Skipping cloning.")

# Load
loader = GenericLoader.from_filesystem(
    repo_path+"/libs/langchain/langchain",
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
# Define the tools for the agent to use

# ##
# # web retreiver tool
# ##
# urls = [
#    "https://developer.chrome.com/docs/extensions/reference/api/alarms",
#    "https://developer.chrome.com/docs/extensions/reference/api/notifications",
#    "https://developer.chrome.com/docs/extensions/reference/api/history",
# ]

# docs = [WebBaseLoader(url).load() for url in urls]
# docs_list = [item for sublist in docs for item in sublist]

# text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
#     chunk_size=100, chunk_overlap=50
# )
# doc_splits = text_splitter.split_documents(docs_list)

# # Add to vectorDB
# vectorstore = Chroma.from_documents(
#     documents=doc_splits,
#     collection_name="rag-chroma",
#     embedding=OpenAIEmbeddings(),
# )

retriever = vectorstore.as_retriever()
code_retriever_tool = create_retriever_tool(
    retriever,
    "retrieve_documentation",
    "Search and return code about using langchain.",
)

##
# pdf retreiver tool
##

file_path = "./add_files/resume.pdf"
loader = PyPDFLoader(file_path)
pages = loader.load_and_split()

vector_store = Chroma.from_documents(pages, OpenAIEmbeddings())
retriever = vector_store.as_retriever()
pdf_retriever_tool = create_retriever_tool(
    retriever,
    "retrieve_pdf_contents",
    "Search and return information from the pdf",
)

##
# Create file tool
##

@tool
def createFile(file_name: str, file_content: str) -> str:
    """Create a file named file_name with content file_content

    Args:
        file_name: name of file
        file_content: what goes inside file
    """
    f = open("./tests/one-agent/rag/" + file_name, "a")
    f.write(file_content)
    f.close()

    return "file created!"

# Augment the LLM with tools
tools = [code_retriever_tool, createFile]

model = ChatAnthropic(model="claude-3-5-sonnet-latest", temperature=0)

# Initialize memory to persist state between graph runs
#checkpointer = MemorySaver()

pre_built_agent = create_react_agent(model, tools=tools)

# Pass in:
# (1) the augmented LLM with tools
# (2) the tools list (which is used to create the tool node)

# Show the agent
#display(Image(pre_built_agent.get_graph().draw_mermaid_png()))

# Invoke
messages = [HumanMessage(content="Can you write some code that enhances the sql agent example to also be able to do web retrieval?")]
messages = pre_built_agent.invoke({"messages": messages})
                                  
for m in messages["messages"]:
    m.pretty_print()
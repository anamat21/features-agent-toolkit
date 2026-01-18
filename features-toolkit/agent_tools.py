from langchain_core.tools import tool
import os
import tempfile
import subprocess
from typing import Dict

from dotenv import load_dotenv
load_dotenv()

from collections import Counter
from git import Repo
from langchain_text_splitters import Language
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import LanguageParser
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools.retriever import create_retriever_tool
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings.sentence_transformer import (
    SentenceTransformerEmbeddings,
)

from langchain_text_splitters import RecursiveCharacterTextSplitter

import fileinput

from diff_understander import FileDiffEditor

from feature_tools import build_repo_graph

class AgentTools:
    def __init__(self):
        self.repo_path = None
        self.repo_name = None
        self.vectorstore = None
        self.code_retriever_tool = None

    def create_repo_graph(self, repo_path, use_features):
        testing = False

        if repo_path == "default":
            current_repo = 0
            current_swe_exp = -2
            testing = True

        if repo_path == "test1":
            current_repo = 2
            current_swe_exp = 0
            testing = True

        if repo_path == "test2":
            current_repo = 3
            current_swe_exp = 1
            testing = True

        if repo_path == "test3":
            current_repo = 4
            current_swe_exp = 2
            testing = True

        if repo_path == "test4":
            current_repo = 5
            current_swe_exp = 3
            testing = True

        if repo_path == "test5":
            current_repo = 6
            current_swe_exp = 4
            testing = True

        if testing:
            repo_paths = ["langchain_repo", "pickledb_repo", "sphinx_repo", "astropy_repo", "django_repo", "sqlfluff_repo", "pvlib_repo"]
            additional_paths = ["/libs/langchain_v1/langchain/", "", "/sphinx/", "/astropy/", "/django/", "/src/sqlfluff/", "/pvlib/"]
            repo_urls = ["https://github.com/langchain-ai/langchain", "https://github.com/patx/pickledb", "https://github.com/sphinx-doc/sphinx", "https://github.com/astropy/astropy", "https://github.com/django/django", "https://github.com/sqlfluff/sqlfluff", "https://github.com/pvlib/pvlib-python"]
            commit_hashes = ["7bdc11e87c7d86dcc2a087eccb7a7c129a473415", "a5917978be39d13cd90b517e1de4e7a539ffaa48", "580e644f24f1c5ae5b94784fb73a9953a178fd26", "a820c139ccbe6d1865d73c4a459945cd69899f8f", "e326fa53038f616d949e4f981dab6187d2ca9470", "30c62e368529df01faa609d6b38456a7b0db9b53"]

            if current_repo < 2:
                # Clone
                repo_path = repo_paths[current_repo]

                if not os.path.exists(repo_path):
                    repo = Repo.clone_from(repo_urls[current_repo], to_path=repo_path)
                else:
                    print(f"The directory '{repo_path}' already exists. Skipping cloning.")

            else:
                repo_path = repo_paths[current_repo]
                
                # Clone the repository
                if not os.path.exists(repo_path):
                    repo = Repo.clone_from(repo_urls[current_repo], to_path=repo_path)

                    # Checkout the specific version (commit hash, tag, or branch name)
                    repo.git.checkout(commit_hashes[current_swe_exp])
                    print(f"Repository cloned to {repo_path} and checked out to {repo_path}")
                else:
                    print(f"The directory '{repo_path}' already exists. Skipping cloning.")

            repo_path += additional_paths[current_repo]

            self.repo_path = repo_path
            self.repo_name = repo_paths[current_repo]

        else:
            self.repo_name = repo_path.name
            repo_path = str(repo_path)

        self.repo_path = repo_path

        # Load
        loader = GenericLoader.from_filesystem(
            repo_path,
            glob="**/*",
            suffixes=[".py"],
            parser=LanguageParser(language=Language.PYTHON, parser_threshold=500)
        )
        documents = loader.load()

        # Split documents
        python_splitter = RecursiveCharacterTextSplitter.from_language(language=Language.PYTHON, 
                                                                    chunk_size=2000, 
                                                                    chunk_overlap=200)
        texts = python_splitter.split_documents(documents)


        # Add to vectorDB
        self.vectorstore = Chroma.from_documents(
            documents=texts,
            collection_name="rag-chroma",
            embedding=OpenAIEmbeddings(),
        )

        retriever = self.vectorstore.as_retriever()
        self.code_retriever_tool = create_retriever_tool(
            retriever,
            "retrieve_code",
            "Search and return code from repository.",
        )

        print("Building graph...")
       
        return build_repo_graph(repo_path, use_features)

    def _createDirectory(self, directory_name: str, path: str) -> str:
        """Create a new directory at the given path.

        Args:
            directory_name: where the new directory will be
            path: where the new directory will be
        """

        try:
            os.mkdir(self.repo_path+path+"/"+directory_name)
            print(f"Directory '{directory_name}' created successfully.")
        except FileExistsError:
            print(f"Directory '{directory_name}' already exists.")
        except PermissionError:
            print(f"Permission denied: Unable to create '{directory_name}'.")
        except Exception as e:
            print(f"An error occurred: {e}")

        return "directory created!"

    def _createFile(self, file_path: str, file_name: str, file_content: str) -> str:
        """Create a file named file_name with content file_content. The file is in the file_path repository.

        DON'T CREATE EMPTY FILES

        Args:
            file_path (str): where file will be
            file_name (str): name of file
            file_content (str): what goes inside file
        """
        if file_content == "":
            return "ERROR! Add file_content parameter when calling this tool."
        
        if file_path == ".":
            file_path = ""

        with open(self.repo_path + file_path +"/" + file_name, "w") as file:
            # Write new content to the file
            file.write(file_content)

        return "file created!"

    def _readFile(self, file_path: str, file_name: str) -> str:
        """Get the contents of a file named file_name. The file is in the file_path repository.

        Args:
            file_path (str): where file is
            file_name (str): name of file
        """
        value = ""
        counter = 1

        try:
            with open(self.repo_path + file_path + "/" + file_name, 'r') as file:
                lines = file.readlines()

                for line in lines:
                    value += str(counter) + ":" + line
                    counter += 1

        except FileNotFoundError:
            return f"Error: File not found: {self.repo_path + file_path + "/" + file_name}. Remember, don't include root directory in path."

        return value

    def _editFile(self, file_path: str, diff_content: str, **kwargs) -> str:
        """
        Edit the file at file_path using diff format. 
        
        Args:
            file_path: Path to the file to edit
            diff_content: The diff content to apply
            **kwargs: Additional options (create_backups, dry_run, diff_format)
        
        """

        editor = FileDiffEditor(
            create_backups=kwargs.get('create_backups', True),
            dry_run=kwargs.get('dry_run', False)
        )
        
        result = editor.apply_diff(
            self.repo_path+file_path, 
            diff_content, 
            kwargs.get('diff_format', 'auto')
        )
        
        return "file edited!"

    def _duplicate_remover(self, code_block: str) -> str:
        """
        Check if the newly promposed code already exists in the codebase.
        
        Args:
            code_block (str): A string containing the code that will be compared.
        
        """

        # semantic search of code in codebase
        similar_ones = self.vectorstore.similarity_search(code_block)

        return similar_ones[0]

    def _pylint_tool(self, file_name: str, path: str) -> Dict[str, str]:    
        """    
        Analyze a Python file using pylint and retrieve linting results.    
        Args:        
        - file_name (str): The name of the file.    
        - path: the path of file containing the code, without the file name.
        Returns:        Dict[str, str]: A dictionary containing:            
        - 'stdout': The standard output from pylint           
        - 'stderr': The standard error output from pylint    
        """    

        code_block = ""

        with open(self.repo_path + path + "/" + file_name, 'r') as file:
            code_block = file.read()

        with tempfile.NamedTemporaryFile(dir= self.repo_path+path, mode="w", suffix=".py", delete=False) as temp:
            temp.write(code_block)
            temp_path = temp.name
        # File is now closed and accessible by other processes

        try:
            result = subprocess.run(
                ["python", "-m", "pylint", temp_path, "--output-format=json", "--disable=C,E0401"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            return {
                "stdout": result.stdout,
                "stderr": result.stderr
            }
        finally:
            os.remove(temp_path)

    def get_tools(self):
        @tool
        def createDirectory(directory_name: str, path: str) -> str:
            """Create a new directory at the given path.

            Args:
                directory_name: where the new directory will be
                path: where the new directory will be
            """
            return self._createDirectory(directory_name, path)
        
        @tool
        def createFile(file_path: str, file_name: str, file_content: str = "") -> str:
            """Create a file named file_name with content file_content. The file is in the file_path repository.

            DON'T CREATE EMPTY FILES

            Args:
                file_path (str): where file will be
                file_name (str): name of file
                file_content (str): what goes inside file
            """
            return self._createFile(file_path, file_name, file_content)
        
        @tool
        def readFile(file_path: str, file_name: str) -> str:
            """Get the contents of a file named file_name. The file is in the file_path repository.

            Args:
                file_path (str): where file is
                file_name (str): name of file
            """
            return self._readFile(file_path, file_name)

        @tool
        def editFile(file_path: str, diff_content: str, **kwargs) -> str:
            '''
                Finds existing feature most semantically similar. Creates yaml file of feature structure.
                Args:        
                - feature_promp (str): The feature you want to look for.
                Returns:        
                - Three most similar features and their files, classes, and functions
            '''
            return self._editFile(file_path, diff_content, **kwargs)
        
        @tool
        def duplicate_remover(code_block: str) -> str:
            """
            Check if the newly promposed code already exists in the codebase.
            
            Args:
                code_block (str): A string containing the code that will be compared.
            
            """
            return self._duplicate_remover(code_block)
        
        @tool
        def pylint_tool(file_name: str, path: str) -> Dict[str, str]: 
            """    
            Analyze a Python file using pylint and retrieve linting results.    
            Args:        
            - file_name (str): The name of the file.    
            - path: the path of file containing the code, without the file name.
            Returns:        Dict[str, str]: A dictionary containing:            
            - 'stdout': The standard output from pylint           
            - 'stderr': The standard error output from pylint    
            """ 
            return self._pylint_tool(file_name, path)

        return [createDirectory, createFile, readFile, editFile, duplicate_remover, pylint_tool] 

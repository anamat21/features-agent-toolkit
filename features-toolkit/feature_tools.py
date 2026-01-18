from langchain_core.tools import tool
import os

from langchain_text_splitters import Language
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import LanguageParser
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain.tools.retriever import create_retriever_tool

from langchain_text_splitters import RecursiveCharacterTextSplitter
from collections import Counter
from langchain_core.vectorstores import InMemoryVectorStore
from openai import OpenAI
from pydantic import BaseModel

import networkx as nx

from graph_to_yaml import networkx_to_yaml, save_graph_as_yaml, save_feature_node_to_yaml, multidigraph_to_json
from feature_clustering import cluster_repo_graph

import sys
sys.path.append('ast-experiments')
from locAgent_build_graph import build_graph, traverse_directory_structure, EDGE_TYPE_IMPORTS
from locAgent_traverse_graph import RepoEntitySearcher, RepoDependencySearcher, traverse_graph_structure, traverse_tree_structure

# three tools: build graph, feature context extractor, efficiency tool

def build_repo_graph(repo_path, use_features):
        '''
        Builds adjecancy graph using locAgent. Saves graph as yaml file.

        Returns networkX graph, structure of repo as a string, and the clusterer for features.
        '''
        graph = build_graph(repo_path)

        if use_features:
            clusters, clusterer, summary = cluster_repo_graph(graph)
        else:
            clusterer = None

        inherit_list = []
        edge_types = []
        for u, v, data in graph.edges(data=True):
            if data['type'] == EDGE_TYPE_IMPORTS:
                inherit_list.append((u, v))

            edge_types.append(data['type'])
        
        print(Counter(edge_types))

        node_types = []
        for node, data in graph.nodes(data=True):
            node_types.append(data['type'])

        print(Counter(node_types))

        xml_file = networkx_to_yaml(graph)

        save_graph_as_yaml(graph, "repo_graph.yaml")

        structure = traverse_directory_structure(graph)

        multidigraph_to_json(graph)

        if use_features:
            print("\nCluster summary:")
            for cluster_id, info in summary.items():
                print(f"  Cluster {cluster_id}: {info['size']} nodes")
                print(f"    Types: {info['node_types']}")
                print(f"    Top terms: {info['top_terms'][:5]}")
                print(f"    Sample nodes: {info['nodes'][:3]}")
                print()

        return graph, structure, clusterer

class FeatureTools:
    def __init__(self, graph, vectorstore, retreiver, clusterer):
        self.graph = graph
        self.vectorstore = vectorstore
        self.code_retriever_tool = retreiver
        self.clusterer = clusterer

    def _find_code_from_graph(self, node_id):
        '''
        Returns code in repository based on graph node id
        args:
        - node_id: the node id, the node you want to see the code for
        returns:
        - string containing code from node
        '''
        if ':' in node_id:
            file_part, class_part = node_id.split(':', 1)
            normalized = os.path.normpath(file_part) + ':' + class_part
        else:
            normalized = os.path.normpath(node_id)

        node_id = normalized

        if node_id not in self.graph.nodes:
            return "Node not found, make sure to use correct ID."

        result = ""

        node_data = self.graph.nodes[node_id]
        if node_data:
            for key, value in node_data.items():
                if key == 'code' and value :
                    result += "Code for node: " + node_id + "\n"
                    result += value
                    result += "\n"

        return result

    def _traverse_subgraph(self, node_id):
        '''
        Traverses the graph starting from a specific node. Use this tool to find all the connections a node contains.
        args:
        - node_id: the ID of the node you want to start traversing at
        returns:
        - string containing a graph summary of the node
        '''

        if ':' in node_id:
            file_part, class_part = node_id.split(':', 1)
            normalized = os.path.normpath(file_part) + ':' + class_part
        else:
            normalized = os.path.normpath(node_id)

        node_id = normalized

        if node_id not in self.graph.nodes:
            return "Node not found, make sure to use correct ID."

        result = ""

        result += "Node: "+node_id+"\n"
        subg = traverse_graph_structure(self.graph, [node_id])
        result += subg
        result += "\n"

        return result

    def _search_repo_graph(self, search_prompt):
        '''
        Finds nodes containing the most similar code.
        args:
        - search_prompt (str): pseudo code
        returns:
        - a list of node_ids
        '''

        code_vector_store = self.vectorstore

        retrieval_outputs = code_vector_store.similarity_search(search_prompt)

        nodes = []

        for output in retrieval_outputs:
            output = output.page_content
            for node_id in self.graph.nodes():
                
                node_data = self.graph.nodes[node_id]
                if node_data:
                    for key, value in node_data.items():
                        if key == 'code' and value :
                            if (value in output or output in value) and node_id not in nodes:
                                nodes.append(node_id)

        return nodes

    def _get_feature_context_old(self, feature_prompt):
        '''
        Finds existing feature most semantically similar. Creates yaml file of feature structure.
        Args:        
        - feature_promp (str): The feature you want to look for.
        Returns:        
        - Three most similar features and their files, classes, and functions
        '''

        if self.graph == "none":
            return "Please build graph first!"
        
        documents = []

        for node_id in self.graph.nodes():
            # Add node attributes
            node_data = self.graph.nodes[node_id]
            if node_data['type'] == 'feature':
                documents.append(Document(page_content=node_id))

        
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vector_store = InMemoryVectorStore(embeddings)
        ids = vector_store.add_documents(documents)
        
        results = vector_store.similarity_search(feature_prompt)

        final = "These are the most similar features and their files, classes, and functions: \n"

        for i, result in enumerate(results):
            feature_node = result.page_content

            final += "Feature #"+str(i+1)+": "+feature_node+"\n"
            subg = traverse_graph_structure(self.graph, [feature_node])
            final += subg
            final += "\n"

        return final
    
    def _get_feature_context(self, feature_prompt):
        '''
        Finds 10 most similar nodes in cluster. 
        Args:        
        - feature_promp (str): The feature you want to look for.
        Returns:        
        - Ten most closely related classes and functions
        '''

        if self.graph == "none":
            return "Please build graph first!"
        
        node_id = self._search_repo_graph(feature_prompt)[0]

        if ':' in node_id:
            file_part, class_part = node_id.split(':', 1)
            normalized = os.path.normpath(file_part) + ':' + class_part
        else:
            normalized = os.path.normpath(node_id)

        node_id = normalized
        
        results = self.clusterer.get_k_nearest_in_cluster(node_id, 10)

        final = "These are the most closely related classes and functions: \n"

        for i, result in enumerate(results):
            final += "Node #"+str(i+1)+": "+result[0]+"\n"

        return final

    def _code_efficiency(self, pseudo_code):
        '''
        Retrieves code based on pseudo code. Returns token budget or whether or not the code already exists in codebase.
        '''
        code_vector_store = self.vectorstore

        results = code_vector_store.similarity_search_with_score(pseudo_code)
        doc, score = results[0]

        class RelevantCode(BaseModel):
            code: str
            
        client = OpenAI()

        completion = client.beta.chat.completions.parse(
        model="gpt-4o-2024-08-06",
        messages=[
            {"role": "system", "content": "Extract the relevant code from this code snippet, based on the pseudo code. Code snippet: " + doc.page_content},
            {"role": "user", "content": "Pseudo code: " + pseudo_code},
        ],
        response_format=RelevantCode,
        )

        event = completion.choices[0].message.parsed

        if score > 0.8:
            return {"token_budget": -1, "content": event.code}
        else:    
            token_budget = len(event.code)/4
            return {"token_budget": token_budget, "content": ""}
        
    def get_tools(self):
        @tool
        def find_code_from_graph(node_id: str) -> str:
            '''
            Returns code in repository based on graph node id
            args:
            - node_id: the node id, the node you want to see the code for
            returns:
            - string containing code from node
            '''
            return self._find_code_from_graph(node_id)
        
        @tool
        def traverse_subgraph(node_id: str) -> str:
            '''
            Traverses the graph starting from a specific node. Use this tool to find all the connections a node contains.
            args:
            - node_id: the ID of the node you want to start traversing at
            returns:
            - string containing a graph summary of the node
            '''
            return self._traverse_subgraph(node_id)
        
        @tool
        def search_repo_graph(search_prompt: str) -> str:
            '''
            Finds nodes containing the most similar code.
            args:
            - search_prompt (str): what code are you searching for
            returns:
            - a list of node_ids
            '''
            return self._search_repo_graph(search_prompt)

        @tool
        def get_feature_context(feature_prompt: str) -> str:
            '''
            Finds existing feature most semantically similar. Creates yaml file of feature structure.
            Args:        
            - feature_promp (str): The feature you want to look for.
            Returns:        
            - Three most similar features and their files, classes, and functions
            '''
            return self._get_feature_context(feature_prompt)
        
        @tool
        def get_feature_context(feature_prompt: str) -> str:
            '''
            Finds existing feature most semantically similar. Creates yaml file of feature structure.
            Args:        
            - feature_promp (str): The feature you want to look for.
            Returns:        
            - Three most similar features and their files, classes, and functions
            '''
            return self._get_feature_context(feature_prompt)
        
        @tool
        def code_efficiency(pseudo_code: str) -> str:
            '''
            Retrieves code based on pseudo code. Returns token budget or whether or not the code already exists in codebase.
            '''
            return self._code_efficiency(pseudo_code)

        return [find_code_from_graph, traverse_subgraph, search_repo_graph, get_feature_context, code_efficiency]   

    if __name__ == "__main__":
        _search_repo_graph("pydantic tool wrapper")

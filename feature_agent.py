"""
Simple console app for running coding agent with custom repositories.
Simplified version of the LangGraph multi-agent system.
"""

import os
import threading
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from langchain_core.messages import HumanMessage
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
import json
from langchain_core.tools import tool

import webview

import sys
sys.path.append('features-toolkit')

# Import tools from existing modules
from agent_tools import (
    AgentTools
)
from feature_tools import (
    FeatureTools
)

class FeatureAgentConsole:
    """Cconsole interface for the coding agent."""
    
    def __init__(self):
        self.repository_path = None
        self.repository_name = None
        self.repository_structure = None
        self.llm = ChatAnthropic(model="claude-3-7-sonnet-latest")
        self.memory = MemorySaver()
        self.agent = None
        self.tools_enabled = {'graph': True, 'efficiency': True, 'feature': True}
        self.agentTools = None
        self.featureTools= None
        
    def make_system_prompt(self, suffix) -> str:
        """Generate system prompt for the agent."""
        base_prompt = (
            f"You're a software engineer implementing new features in {self.repository_name}. "
            f"Repository path: {self.repository_path} "
            f"This is the structure of the repository: {self.repository_structure} "
            "If you have the final answer or deliverable, "
            "prefix your response with FINAL ANSWER so the team knows to stop.\n\n"

            f"Additional instructions:\n{suffix}"
        )
        
        return base_prompt
    
    def set_repository(self, repo_path: str):
        """Set the repository path and load its structure."""
        self.agentTools = AgentTools()

        if repo_path == "default":
            self.repository_path = "./langchain_repo"
            self.repository_name = "Langchain"
            graph, struc, clusterer = self.agentTools.create_repo_graph(repo_path, True)

            self.featureTools = FeatureTools(graph, self.agentTools.vectorstore, self.agentTools.code_retriever_tool, clusterer)

            self.repository_structure = struc

            print(f"✓ Repository set: {self.repository_name}")
            print(f"  Path: {self.repository_path}")
            return True
        
        else:
            repo_path = Path(repo_path).expanduser().resolve()

            if not repo_path.exists():
                print(f"Error: Repository path does not exist: {repo_path}")
                return False
            
            if not repo_path.is_dir():
                print(f"Error: Path is not a directory: {repo_path}")
                return False
            
            self.repository_path = str(repo_path)
            self.repository_name = repo_path.name
            
            # Load repository structure
            try:
                # You may need to adjust get_repo_structure to accept a path parameter
                graph, struc, clusterer = self.agentTools.create_repo_graph(repo_path, True)
                self.featureTools = FeatureTools(graph, self.agentTools.vectorstore, self.agentTools.code_retriever_tool, clusterer)

                self.repository_structure = struc
                
                print(f"✓ Repository set: {self.repository_name}")
                print(f"  Path: {self.repository_path}")
                return True
            except Exception as e:
                print(f"Error loading repository structure: {e}")
                return False

    
    def create_agent(self):
        """Create the coding agent with current configuration."""
        if not self.repository_path:
            print("Error: Repository not set. Use set_repository() first.")
            return False
        
        coder_prompt = ""

        prompt_path = "features-toolkit/prompts/coder_all_tools.txt"

        with open(prompt_path) as f:
            coder_prompt = f.read()

        feature_tools = self.featureTools.get_tools()
        agent_tools = self.agentTools.get_tools()
        
        self.agent = create_react_agent(
            self.llm,
            tools=feature_tools+agent_tools,
            prompt=self.make_system_prompt(
            coder_prompt
            ),
            checkpointer=self.memory
        )
        
        enabled_tools = [k for k, v in self.tools_enabled.items() if v]
        print(f"✓ Agent created")
        print(f"  Enabled tools: {', '.join(enabled_tools) if enabled_tools else 'base tools only'}")
        return True
    
    def run_task(self, task: str, thread_id: str = "1", recursion_limit: int = 40):
        """Run a coding task with the agent."""
        if not self.agent:
            print("Error: Agent not initialized. Run create_agent() first.")
            return
        
        config = {
            "recursion_limit": recursion_limit,
            "configurable": {"thread_id": thread_id}
        }
        
        inputs = {"messages": [HumanMessage(content=task)]}
        
        print(f"\n{'='*60}")
        print(f"Running task: {task}")
        print(f"{'='*60}\n")
        
        try:
            self.print_stream(self.agent.stream(inputs, config, stream_mode="values"))
        except Exception as e:
            print(f"\nError during execution: {e}")

    def print_stream(self, stream):
        """A utility to pretty print the stream."""
        for s in stream:
            message = s["messages"][-1]
            if isinstance(message, tuple):
                print(message)
            else:
                message.pretty_print()

    def start_cluster_webview(self):
        class Api:
            def get_clusters(self):
                path = Path(__file__).parent / "repo_clusters.json"
                with open(path, "r") as f:
                    return json.load(f)

        api = Api()

        webview.create_window(
            "Cluster Visualization",
            "repo_clusters_site.html",
            js_api=api,
            width=1000,
            height=800
        )

        webview.start()
    
    def start_graph_webview(self):
        """Start webview"""
        class Api:
            def get_clusters(self):
                path = Path(__file__).parent / "repo_graph.json"
                with open(path, "r") as f:
                    return json.load(f)

        api = Api()

        webview.create_window(
            "Graph Visualization",
            "repo_graph_site.html",
            js_api=api,
            width=1000,
            height=800
        )

        webview.start()

    def setup_interactive(self):
        """Interactive setup for repository and prompt."""
        print("\n=== Repository Setup ===")
        while True:
            repo_path = input("Enter repository path: ").strip()
            if repo_path:
                if self.set_repository(repo_path):
                    break
            else:
                print("Repository path cannot be empty")
        
        # Create agent
        self.create_agent()

    def interactive_mode(self):
        """Run in interactive console mode."""
        print("\n" + "="*60)
        print("   Feature Coding Agent")
        print("="*60)
        
        self.setup_interactive()
        
        print("\n=== Ready to accept tasks ===")
        print("Enter 'quit' to exit, 'reconfigure' to change settings\n")
        print("Enter 'graph' to see graph visualization, 'cluster' to see cluster visualization\n")

        while True:
            task = input("\nEnter task or command: ").strip()
            
            if task.lower() == 'quit':
                print("Goodbye!")
                break
            elif task.lower() == 'reconfigure':
                self.setup_interactive()
            elif task.lower() == 'graph':
                self.start_graph_webview()
            elif task.lower() == 'cluster':
                self.start_cluster_webview()
            elif task:
                self.run_task(task)
            else:
                print("Please enter a task or command.")

def main():
    """Main entry point."""
    console = FeatureAgentConsole()
    
    console.interactive_mode()

if __name__ == "__main__":
    main()
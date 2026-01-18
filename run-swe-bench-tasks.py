
"""
Sequential task runner for coding agents with multiple repositories.
Runs tasks one after another in order.
"""

import os
import threading
from pathlib import Path
from langchain_core.messages import HumanMessage
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
import json
from datetime import datetime
import time
import sys

sys.path.append('features-toolkit')

from agent_tools import AgentTools
from feature_tools import FeatureTools


class SWEBenchAgentRunner:
    """For running SWEBench experiments."""
    
    def __init__(self):
        self.results = []
        
    def create_agent_instance(self, swe_bench_prob, task_id, use_feature_tools):
        """Create a single agent instance for a specific repository."""
        try:
          
            agent_tools_instance = AgentTools()
            graph, struc, clusterer = agent_tools_instance.create_repo_graph(swe_bench_prob, use_feature_tools)
            
            repository_name = agent_tools_instance.repo_name
            repository_path = agent_tools_instance.repo_path

            if use_feature_tools:
                feature_tools_instance = FeatureTools(
                    graph, 
                    agent_tools_instance.vectorstore, 
                    agent_tools_instance.code_retriever_tool, 
                    clusterer
                )
                
            # Create system prompt
            prompt_path = ""

            if use_feature_tools:
                prompt_path = "features-toolkit/prompts/coder_all_tools.txt"
            else:
                prompt_path = "features-toolkit/prompts/coder_no_tools.txt"

            with open(prompt_path) as f:
                coder_prompt = f.read()
            
            system_prompt = (
                f"You're a software engineer implementing new features in {repository_name}. "
                f"Repository path: {repository_path} "
                f"This is the structure of the repository: {struc} "
                "If you have the final answer or deliverable, "
                "prefix your response with FINAL ANSWER so the team knows to stop.\n\n"
                f"Additional instructions:\n{coder_prompt}"
            )
            
            # Create LLM and agent
            llm = ChatAnthropic(model="claude-sonnet-4-5")
            memory = MemorySaver()
            
            tools = agent_tools_instance.get_tools()

            if use_feature_tools:
                feature_tools = feature_tools_instance.get_tools()
                tools = tools + feature_tools
            
            agent = create_react_agent(
                llm,
                tools=tools,
                prompt=system_prompt,
                checkpointer=memory
            )
            
            return {
                'agent': agent,
                'repository_name': repository_name,
                'repository_path': repository_path,
                'task_id': task_id,
                'using_feature_tools': use_feature_tools
            }
            
        except Exception as e:
            print(f"Error creating agent for task {task_id}: {e}")
            return None
    
    def run_single_task(self, task_config):
        """Run a single task with its own agent instance."""
        task_id = task_config['task_id']
        repo_path = task_config['repo_path']
        task_description = task_config['task']
        recursion_limit = task_config.get('recursion_limit', 60)
        use_feature_tools = task_config['use_feature_tools']
        
        start_time = datetime.now()
        
        print(f"\n[Task {task_id}] Starting: {task_description[:50]}...")
        
        try:
            # Create agent instance
            agent_instance = self.create_agent_instance(repo_path, task_id, use_feature_tools)
            
            if not agent_instance:
                return {
                    'task_id': task_id,
                    'status': 'failed',
                    'error': 'Failed to create agent instance',
                    'duration': (datetime.now() - start_time).total_seconds()
                }
            
            # Configure and run agent
            config = {
                "recursion_limit": recursion_limit,
                "configurable": {"thread_id": f"task_{task_id}", "repo": repo_path, "usingFeatureTools": use_feature_tools}
            }
            
            inputs = {"messages": [HumanMessage(content=task_description)]}
            
            # Collect results
            messages = []
            for s in agent_instance['agent'].stream(inputs, config, stream_mode="values"):
                message = s["messages"][-1]
                messages.append(str(message))
            
            duration = (datetime.now() - start_time).total_seconds()
            
            result = {
                'task_id': task_id,
                'status': 'completed',
                'repository': agent_instance['repository_name'],
                'task': task_description,
                'messages': messages,
                'duration': duration,
                'usingFeatureTools': use_feature_tools
            }
            
            print(f"[Task {task_id}] ✓ Completed in {duration:.2f}s")
            
            return result
            
        except Exception as e:
            duration = (datetime.now() - start_time).total_seconds()
            print(f"[Task {task_id}] ✗ Failed: {e}")
            
            return {
                'task_id': task_id,
                'status': 'failed',
                'error': str(e),
                'duration': duration
            }
    
    def run_sequential_tasks(self, task_configs):
        """Run multiple tasks sequentially, one after another."""
        print(f"\n{'='*60}")
        print(f"Starting {len(task_configs)} tasks sequentially")
        print(f"{'='*60}\n")
        
        start_time = datetime.now()
        results = []
        
        # Run each task one at a time
        for i, task_config in enumerate(task_configs, 1):
            print(f"\n{'='*60}")
            print(f"Running task {i} of {len(task_configs)}")
            print(f"{'='*60}")
            
            result = self.run_single_task(task_config)
            results.append(result)

            if i < len(task_configs):
                print(f"\n⏸️  Cooldown: waiting 75 seconds before next task...")
                time.sleep(75)
        
        total_duration = (datetime.now() - start_time).total_seconds()
        
        # Print summary
        self.print_summary(results, total_duration)
        
        return results
    
    def print_summary(self, results, total_duration):
        """Print execution summary."""
        print(f"\n{'='*60}")
        print("EXECUTION SUMMARY")
        print(f"{'='*60}")
        print(f"Total time: {total_duration:.2f}s")
        print(f"Total tasks: {len(results)}")
        
        completed = sum(1 for r in results if r['status'] == 'completed')
        failed = sum(1 for r in results if r['status'] == 'failed')
        
        print(f"Completed: {completed}")
        print(f"Failed: {failed}")
        
        print(f"\n{'='*60}")
        print("TASK DETAILS")
        print(f"{'='*60}")
        
        for result in sorted(results, key=lambda x: x['task_id']):
            status_symbol = "✓" if result['status'] == 'completed' else "✗"
            print(f"\n[{status_symbol}] Task {result['task_id']}: {result.get('task', 'N/A')[:60]}")
            print(f"    Status: {result['status']}")
            print(f"    Duration: {result.get('duration', 0):.2f}s")
            if result['status'] == 'failed':
                print(f"    Error: {result.get('error', 'Unknown error')}")
        
        print(f"\n{'='*60}\n")
    
    def save_results(self, results, output_file="task_results2.json"):
        """Save results to JSON file."""
        output_path = Path(output_file)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"Results saved to: {output_path}")

def main():

    task_configs = [
        {
            'task_id': 1,
            'repo_path': 'test1',
            'task': "inherited-members should support more than one class"
                    "**Is your feature request related to a problem? Please describe.**"
                    "I have two situations:"
                    "- A class inherits from multiple other classes. I want to document members from some of the base classes but ignore some of the base classes"
                    "- A module contains several class definitions that inherit from different classes that should all be ignored (e.g., classes that inherit from list or set or tuple). I want to ignore members from list, set, and tuple while documenting all other inherited members in classes in the module."
                    "**Describe the solution you'd like**"
                    "The :inherited-members: option to automodule should accept a list of classes. If any of these classes are encountered as base classes when instantiating autoclass documentation, they should be ignored."
                    "**Describe alternatives you've considered**"
                    "The alternative is to not use automodule, but instead manually enumerate several autoclass blocks for a module. This only addresses the second bullet in the problem description and not the first. It is also tedious for modules containing many class definitions.",
            'recursion_limit': 60,
            'use_feature_tools': True
        },
        {
            'task_id': 2,
            'repo_path': 'test4',
            'task': "Enable quiet mode/no-verbose in CLI for use in pre-commit hook"
                    "There seems to be only an option to increase the level of verbosity when using SQLFluff [CLI](https://docs.sqlfluff.com/en/stable/cli.html), not to limit it further."
                    "It would be great to have an option to further limit the amount of prints when running `sqlfluff fix`, especially in combination with deployment using a pre-commit hook. For example, only print the return status and the number of fixes applied, similar to how it is when using `black` in a pre-commit hook:"
                    "![image](https://user-images.githubusercontent.com/10177212/140480676-dc98d00b-4383-44f2-bb90-3301a6eedec2.png)"
                    "This hides the potentially long list of fixes that are being applied to the SQL files, which can get quite verbose.",
            'recursion_limit': 60,
            'use_feature_tools': False
        },
    ]
    
    # Create runner and execute tasks
    runner = SWEBenchAgentRunner()
    results = runner.run_sequential_tasks(task_configs)
    
    # Save results
    runner.save_results(results)


if __name__ == "__main__":
    main()
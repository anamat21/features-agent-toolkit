# Feature based agent toolkit

## Overview
This project defines a couple of agent tools to be used by an LLM-based agent. It uses the Langgraph framework for agent and agent tool creation.

Credit goes to LocAgent for the code used to build a repository graph: https://github.com/gersteinlab/LocAgent.

## Installation and setup

1. Clone or download this project

2. Install required dependencies:
```
   pip install -r requirements.txt
```

3. Set up a .env file. Use this format:
```
OPENAI_API_KEY = {your-api-key}
ANTHROPIC_API_KEY = {your-api-key}

(Optional for LangSmith Observability:)
LANGSMITH_TRACING=true
LANGSMITH_API_KEY = {your-api-key}
```

## Run the project

4. To run SWEBench examples:
- Edit "task_configs" to run any task you like
- Run with: python swe-bench-tasks.py

5. To run interactice console app
- python feature-agent.py

**Note**: This project only works on Python repos.
**Note**: The agent in this project is able to edit files in your repo. Remove this tool in agent_tools.py to disable this behavior.

## Some predefined repos for testing
For repo_path, you can use these predefined repos. See create_repo_graph in agent_tools.py for more info:
- "default": will clone and use the [Langchain repo](https://github.com/langchain-ai/langchain)
- "test1": will clone and use the [Sphinx repo](https://github.com/sphinx-doc/sphinx)
- "test2": will clone and use the [Astropy repo](https://github.com/astropy/astropy) 
- "test3": will clone and use the [Django repo](https://github.com/django/django) 
- "test4": will clone and use the [Sqlfluff repo](https://github.com/sqlfluff/sqlfluff) 
- "test5": will clone and use the [Pvlib repo](https://github.com/pvlib/pvlib-python)

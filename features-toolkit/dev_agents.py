from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent
from langgraph.graph import MessagesState, END
from langgraph.types import Command
from langchain_openai import ChatOpenAI

from agent_tools import code_retriever_tool, createDirectory, createFile, readFile, editFile, pylint_tool, get_repo_structure
from feature_tools import get_feature_context, code_efficiency, search_repo_graph, find_code_from_graph, traverse_subgraph


respositories = ['LangChain', 'PickleDB', 'Sphinx', 'Astropy', 'Django', 'Sqlfluff', 'Pvlib']
descriptions = ["LangChain is a framework for building LLM-powered applications. It helps you chain together interoperable components and third-party integrations to simplify AI application development — all while future-proofing decisions as the underlying technology evolves.",
                "PickleDB is a Lightweight, High-Speed Key-Value Store",
                "Sphinx Makes it easy to create intelligent and beautiful documentation.",
                "Astropy is a single core package for astronomy in Python and foster interoperability between packages used in the field.",
                "Django is a high-level Python web framework that encourages rapid development and clean, pragmatic design.",
                "Sqlfluff is a dialect-flexible and configurable SQL linter.",
                "Pvlib is a community developed toolbox that provides a set of functions and classes for simulating the performance of photovoltaic energy systems and accomplishing related tasks."
                ]

current_repository = 0

repository_structure = get_repo_structure()

def make_system_prompt(suffix: str) -> str:
    return (
        " You're a software engineer implemting new features in your codebase. Use the provided tools to progress towards developing on your product, " + respositories[current_repository] + "." +
        descriptions[current_repository]+
        "This is the structure of the repository:" + repository_structure +
        " If you are unable to fully answer, that's OK, another collegue with different tools "
        " will help where you left off. Execute what you can to make progress."
        " If you or any of the other collegue have the final answer or deliverable,"
        " prefix your response with FINAL ANSWER so the team knows to stop. This is your role: "
        f"\n{suffix}"
    )

llm = ChatAnthropic(model="claude-3-5-sonnet-latest") # llm = ChatOpenAI(model="gpt-4")

# We need a checkpointer to enable human-in-the-loop patterns
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()

def get_next_node(last_message: BaseMessage, goto: str):
    print(goto)
    if "FINAL ANSWER" in last_message.content:
        # Any agent decided the work is done
        return "deploy"
    return goto

experiments = {1: ("coder_all_tools.txt", '111'), 2: ("coder_no_tools.txt", '000'), 3: ("coder_no_graph.txt", '011'), 4: ("coder_no_feature.txt", '110'), 5: ("coder_no_efficiency.txt", '101')}
run_experiment = 1

coder_prompt = ""

prompt_path = "features-toolkit/prompts/"+ experiments[run_experiment][0]

with open(prompt_path) as f:
  coder_prompt = f.read()

coder_tools = [createFile, editFile, code_retriever_tool, createDirectory, readFile, pylint_tool]

if experiments[run_experiment][1][0] == '1':
    coder_tools.append(search_repo_graph)
    coder_tools.append(find_code_from_graph)
    coder_tools.append(traverse_subgraph)
if experiments[run_experiment][1][1] == '1':
    coder_tools.append(code_efficiency)
if experiments[run_experiment][1][2] == '1':
    coder_tools.append(get_feature_context)

# Coding agent and node
coding_agent = create_react_agent(
    llm,   
    tools=coder_tools,
    prompt=make_system_prompt(
       coder_prompt
    ),
    checkpointer=memory,
)


def coding_node(
    state: MessagesState,
) -> Command[Literal["coder", END]]:
    result = coding_agent.invoke(state)
    goto = get_next_node(result["messages"][-1], END)
    # wrap in a human message, as not all providers allow
    # AI message at the last position of the input messages list
    result["messages"][-1] = HumanMessage(
        content=result["messages"][-1].content, name="coder"
    )
    return Command(
        update={
            # share internal message history of research agent with other agents
            "messages": result["messages"],
        },
        goto=goto,
    )


from langgraph.graph import StateGraph, START

workflow = StateGraph(MessagesState)
# workflow.add_node("designer", design_node)
workflow.add_node("coder", coding_node)
# workflow.add_node("reviewer", review_node)
# workflow.add_node("deploy", test_node)

# workflow.add_edge(START, "designer")
workflow.add_edge(START, "coder")
graph = workflow.compile()

from IPython.display import Image, display

try:
    display(Image(graph.get_graph().draw_mermaid_png()))
    png_graph = graph.get_graph().draw_mermaid_png()
    with open("dev_cycle_graph.png", "wb") as f:
        f.write(png_graph)
except Exception:
    # This requires some extra dependencies and is optional
    pass

# events = graph.stream(
#     {
#         "messages": [
#             (
#                 "user",
#                 "I want a website that helps me track my to do items each week."
#                 "Once the code created scores a 9 out of 10, finish.",
#             )
#         ],
#     },
#     # Maximum number of steps to take in the graph
#     {"recursion_limit": 10},
# )
# for s in events:
#     print(s)
#     print("----")

def print_stream(stream):
    """A utility to pretty print the stream."""
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()

from langchain_core.messages import HumanMessage

exp_repos = ["Langchain1", "Langchain2", "Langchain3", "PickleDB1", "PickleDb2", "PickleDB3", "Sphinx", "Astropy", "Django", "sqlfluff", "pvlib1", "pvlib2"]

config = {"recursion_limit": 40, "configurable": {"thread_id": "8", "tools_used": experiments[run_experiment][1], "repo_prob": exp_repos[1]}, "run_n": 21}

# ## Langgraph
# inputs = {"messages": [("user", "Can you add a new type of edge when creating a graph that awaits for human approval?")]}
# inputs = {"messages": [("user", "Can you add a function for creating agent loops?")]}
# inputs = {"messages": [("user", "Can you add a new type of edge that creates a feedback loop in the graph?")]}

# ## Langchain
# inputs = {"messages": [("user", "Create a tool wrapper that supports Pydantic/JSON Schema input/output validation and automatic OpenAI function call compatibility.")]}
inputs = {"messages": [("user", "Add the capability to stream results from multiple tools concurrently, with early output (like a race condition / winner-takes-all pattern)")]}
# inputs = {"messages": [("user", "Create a new type of agent that reflects on its responses every few messages.")]}

# ## PickleDB
# inputs = {"messages": [("user", "Create a simple user settings manager using PickleDB that can store and retrieve settings like theme, language, and notifications.")]}
# inputs = {"messages": [("user", "Implement a search() method that can filter based on value conditions.")]}
# inputs = {"messages": [("user", "Add snapshot functionality that can save and restore database states.")]}

# ## Sphinx
# inputs = {"messages": [("user", "inherited-members should support more than one class"
# "**Is your feature request related to a problem? Please describe.**"
# "I have two situations:"
# "- A class inherits from multiple other classes. I want to document members from some of the base classes but ignore some of the base classes"
# "- A module contains several class definitions that inherit from different classes that should all be ignored (e.g., classes that inherit from list or set or tuple). I want to ignore members from list, set, and tuple while documenting all other inherited members in classes in the module."
# "**Describe the solution you'd like**"
# "The :inherited-members: option to automodule should accept a list of classes. If any of these classes are encountered as base classes when instantiating autoclass documentation, they should be ignored."
# "**Describe alternatives you've considered**"
# "The alternative is to not use automodule, but instead manually enumerate several autoclass blocks for a module. This only addresses the second bullet in the problem description and not the first. It is also tedious for modules containing many class definitions.")]}

# ## Astropy
# inputs = {"messages": [("user", "Please support header rows in RestructuredText output"
# "### Description"
# "It would be great if the following would work:"
# "```Python"
# ">>> from astropy.table import QTable"
# ">>> import astropy.units as u"
# ">>> import sys"
# ">>> tbl = QTable({'wave': [350,950]*u.nm, 'response': [0.7, 1.2]*u.count})"
# ">>> tbl.write(sys.stdout, format=\"ascii.rst\")"
# "===== ========"
# "wave response"
# "===== ========"
# "350.0 0.7"
# "950.0 1.2"
# "===== ========"
# ">>> tbl.write(sys.stdout, format=\"ascii.fixed_width\", header_rows=[\"name\", \"unit\"])"
# "| wave | response |"
# "| nm | ct |"
# "| 350.0 | 0.7 |"
# "| 950.0 | 1.2 |"
# ">>> tbl.write(sys.stdout, format=\"ascii.rst\", header_rows=[\"name\", \"unit\"])"
# "Traceback (most recent call last):"
# "File \"<stdin>\", line 1, in <module>"
# "File \"/usr/lib/python3/dist-packages/astropy/table/connect.py\", line 129, in __call__"
# "self.registry.write(instance, *args, **kwargs)"
# "File \"/usr/lib/python3/dist-packages/astropy/io/registry/core.py\", line 369, in write"
# "return writer(data, *args, **kwargs)"
# "File \"/usr/lib/python3/dist-packages/astropy/io/ascii/connect.py\", line 26, in io_write"
# "return write(table, filename, **kwargs)"
# "File \"/usr/lib/python3/dist-packages/astropy/io/ascii/ui.py\", line 856, in write"
# "writer = get_writer(Writer=Writer, fast_writer=fast_writer, **kwargs)"
# "File \"/usr/lib/python3/dist-packages/astropy/io/ascii/ui.py\", line 800, in get_writer"
# "writer = core._get_writer(Writer, fast_writer, **kwargs)"
# "File \"/usr/lib/python3/dist-packages/astropy/io/ascii/core.py\", line 1719, in _get_writer"
# "writer = Writer(**writer_kwargs)"
# "TypeError: RST.__init__() got an unexpected keyword argument 'header_rows'"
# "```"
# "### Additional context"
# "RestructuredText output is a great way to fill autogenerated documentation with content, so having this flexible makes the life easier `:-)`"
# )]}

# ## Django 
# inputs = {"messages": [("user", "Add support for SCRIPT_NAME in STATIC_URL and MEDIA_URL"
# "Description"
# "(last modified by Rostyslav Bryzgunov)"
# "By default, {% static '...' %} tag just appends STATIC_URL in the path. When running on sub-path, using SCRIPT_NAME WSGI param, it results in incorrect static URL - it doesn't prepend SCRIPT_NAME prefix."
# "This problem can be solved with prepending SCRIPT_NAME to STATIC_URL in settings.py but that doesn't work when SCRIPT_NAME is a dynamic value."
# "This can be easily added into default Django static tag and django.contrib.staticfiles tag as following:"
# "def render(self, context):"
# "url = self.url(context)"
# "# Updating url here with request.META['SCRIPT_NAME']"
# "if self.varname is None:"
# "return url"
# "context[self.varname] = url"
# "return ''"
# "On more research I found that FileSystemStorage and StaticFilesStorage ignores SCRIPT_NAME as well."
# "We might have to do a lot of changes but I think it's worth the efforts."
# )]}

# ## Sqlfluff
# inputs = {"messages": [("user", "Enable quiet mode/no-verbose in CLI for use in pre-commit hook"
# "There seems to be only an option to increase the level of verbosity when using SQLFluff [CLI](https://docs.sqlfluff.com/en/stable/cli.html), not to limit it further."
# "It would be great to have an option to further limit the amount of prints when running `sqlfluff fix`, especially in combination with deployment using a pre-commit hook. For example, only print the return status and the number of fixes applied, similar to how it is when using `black` in a pre-commit hook:"
# "![image](https://user-images.githubusercontent.com/10177212/140480676-dc98d00b-4383-44f2-bb90-3301a6eedec2.png)"
# "This hides the potentially long list of fixes that are being applied to the SQL files, which can get quite verbose."
# )]}

# ## pvlib
# inputs = {"messages": [("user", "Add Wavelet Variability Model (WVM) for calculating spatial smoothing of irradiance"
# "> > Should I spin this off to a separate issue, since it might be different (and more compartmented) than the broader downscaling discussion?"
# ">"
# "Yes. Let's start a new module with this submission, `scaling.py` comes to mind, but I\'m not enamored of it. Scope will be functions that operate on irradiance, perhaps other variables, to transform temporal or spatial characteristics."
# "Spinoff from [issue #788 ](https://github.com/pvlib/pvlib-python/issues/788). Implementation is a python port of WVM, released as an auxiliary to the Matlab pvlib [here](https://pvpmc.sandia.gov/applications/wavelet-variability-model/). My implementation ports the original model logic, but deviates from the overall package, in that I begin at the point where the user already has a clear sky index to operate on (original starts from GHI and calculates POA clear sky index). I thought this would allow for more flexibility in choice of transposition model, etc, but it does ask a bit more work up front for a user to run the WVM."
# "I am close to completion of a draft and will create a pull request when ready. This is my first contribution to the project (or any open source project really), so please accept my apologies in advance if it takes some guidance."
# )]}
# inputs = {"messages": [("user", "Add variable mapping of read_tmy3"
# "**Is your feature request related to a problem? Please describe.**"
# "This PR proposes that a `map_variables` parameter be added to the `read_tmy3` function. Additionally, the current `rename_columns` parameter (which removes the units from the column names) should be deprecated. See #714 for a discussion on the topic."
# "**Describe the solution you'd like**"
# "A `map_variables` parameter should be added (defaulting to None), and if specified as True then it should override the `rename_columns` parameter and map the column names to standard pvlib names. A deperecation warning should be added stating that the `rename_columns` parameter will be retired starting in pvlib 0.11.0 - the deprecation warning should be silenced if `map_variables` is specified as either True or False."
# )]}

print_stream(graph.stream(inputs, config, stream_mode="values"))
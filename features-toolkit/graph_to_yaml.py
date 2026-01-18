import networkx as nx
import yaml
from typing import Any, Dict, Union, List
from collections import OrderedDict
import json

def prepare_graph_data(graph: nx.Graph, 
                      include_positions: bool = True,
                      include_graph_attrs: bool = True) -> Dict[str, Any]:
    """
    Convert a NetworkX graph to a dictionary structure suitable for YAML serialization.
    """
    
    graph_data = OrderedDict()
    
    # Add metadata
    graph_data['metadata'] = OrderedDict([
        ('type', type(graph).__name__),
        ('directed', graph.is_directed()),
        ('multigraph', graph.is_multigraph()),
        ('node_count', graph.number_of_nodes()),
        ('edge_count', graph.number_of_edges())
    ])
    
    # Add graph attributes if requested
    if include_graph_attrs and hasattr(graph, 'graph') and graph.graph:
        graph_data['graph_attributes'] = dict(graph.graph)
    
    # Add nodes
    nodes_list = []
    for node_id in graph.nodes():
        node_dict = {'id': node_id}
        
        # Add node attributes
        node_data = graph.nodes[node_id]
        if node_data:
            attributes = {}
            for key, value in node_data.items():
                if not include_positions and key in ['pos', 'position']:
                    continue
                # if key == 'code':
                #     continue
                attributes[key] = value
            
            if attributes:
                node_dict['attributes'] = attributes
        
        neighbors = []
            
        for u, v, key in graph.edges(keys=True):
            if u == node_id:
                edge_data = graph.edges[u, v, key]
                if edge_data:
                    neighbors.append({'id': v,
                                      'edge_type': edge_data['type']
                              })

        node_dict['neighbors'] = neighbors
        nodes_list.append(node_dict)
    
    graph_data['nodes'] = nodes_list
    
    return graph_data

def save_feature_node_to_yaml(graph: nx.Graph, node_id: str, filename: str):
    graph_data = OrderedDict()
    
    # Add metadata
    graph_data['metadata'] = OrderedDict([
        ('type', type(graph).__name__),
        ('directed', graph.is_directed()),
        ('multigraph', graph.is_multigraph()),
        ('node_count', graph.number_of_nodes()),
        ('edge_count', graph.number_of_edges())
    ])
    
    # Add nodes
    nodes_list = []
    
    node_dict = {'id': node_id}
    
    # Add node attributes
    node_data = graph.nodes[node_id]
    if node_data:
        attributes = {}
        for key, value in node_data.items():
            attributes[key] = value
        
        if attributes:
            node_dict['attributes'] = attributes
    
    neighbors = []
        
    for u, v, key in graph.edges(keys=True):
        if u == node_id:
            edge_data = graph.edges[u, v, key]
            if edge_data:
                neighbors.append({'id': v,
                                    'edge_type': edge_data['type']
                            })

    node_dict['neighbors'] = neighbors
    nodes_list.append(node_dict)
    
    graph_data['nodes'] = nodes_list

    yaml_string = yaml.dump(
        graph_data, 
        sort_keys=False,
        indent=2,
        width=120,
        allow_unicode=True
    )

    with open(filename, 'w', encoding='utf-8') as f:
        f.write(yaml_string)
    
    print(f"Graph saved to {filename}")


def networkx_to_yaml(graph: nx.Graph, 
                    include_positions: bool = True,
                    include_graph_attrs: bool = True,
                    flow_style: bool = False) -> str:
    """
    Convert a NetworkX graph to YAML format for LLM consumption.
    """
    
    graph_data = prepare_graph_data(graph, include_positions, include_graph_attrs)
    
    # Convert to YAML with custom formatting
    yaml_string = yaml.dump(
        graph_data, 
        default_flow_style=flow_style,
        sort_keys=False,
        indent=2,
        width=120,
        allow_unicode=True
    )
    
    return yaml_string


def save_graph_as_yaml(graph: nx.Graph, 
                      filename: str,
                      include_positions: bool = True,
                      include_graph_attrs: bool = True,
                      flow_style: bool = False) -> None:
    """
    Save a NetworkX graph as a YAML file.
    """
    yaml_string = networkx_to_yaml(graph, include_positions, include_graph_attrs, flow_style)
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(yaml_string)
    
    print(f"Graph saved to {filename}")


def create_llm_context_yaml(graph: nx.Graph, description: str = "") -> str:
    """
    Create a comprehensive YAML representation with additional context for LLMs.
    """
    
    context_data = OrderedDict()
    
    # Add description if provided
    if description:
        context_data['description'] = description
    
    # Add summary information
    context_data['summary'] = OrderedDict([
        ('graph_type', type(graph).__name__),
        ('total_nodes', graph.number_of_nodes()),
        ('total_edges', graph.number_of_edges()),
        ('is_directed', graph.is_directed()),
        ('is_multigraph', graph.is_multigraph()),
        ('density', nx.density(graph) if graph.number_of_nodes() > 1 else 0.0)
    ])
    
    # Add node and edge attribute schemas
    if graph.nodes():
        sample_node = list(graph.nodes())[0]
        node_attrs = list(graph.nodes[sample_node].keys())
        if node_attrs:
            context_data['node_attribute_schema'] = node_attrs
    
    if graph.edges():
        if graph.is_multigraph():
            sample_edge = list(graph.edges(keys=True))[0]
            edge_attrs = list(graph.edges[sample_edge[0], sample_edge[1], sample_edge[2]].keys())
        else:
            sample_edge = list(graph.edges())[0]
            edge_attrs = list(graph.edges[sample_edge[0], sample_edge[1]].keys())
        
        if edge_attrs:
            context_data['edge_attribute_schema'] = edge_attrs
    
    # Add the full graph data
    context_data['graph_data'] = prepare_graph_data(graph)
    
    return yaml.dump(context_data, default_flow_style=False, sort_keys=False, indent=2)

def multidigraph_to_json(graph, output_file="repo_graph.json", edge_type_attr='type'):
    """
    Convert a NetworkX MultiDiGraph to JSON format with structure:
    {source: node, target: node, edge_type: type}
    """
    
    edges_list = []
    
    # Iterate through all edges in the MultiDiGraph
    for source, target, key, data in graph.edges(data=True, keys=True):
        edge_dict = {
            'source': source,
            'target': target,
            'edge_type': data.get(edge_type_attr, 'default')  # Use 'default' if no type specified
        }
        
        edges_list.append(edge_dict)
    
    # Convert to JSON
    json_data = json.dumps(edges_list, indent=2)
    
    if output_file:
        with open(output_file, 'w') as f:
            f.write(json_data)
        print(f"JSON saved to {output_file}")
    else:
        return json_data
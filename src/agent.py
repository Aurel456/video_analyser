from typing import Annotated, TypedDict, List
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from src.graph_manager import KnowledgeGraphManager
import networkx as nx

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    context: str
    model_name: str
    api_key: str

def create_agent(graph_manager: KnowledgeGraphManager):

    def search_graph(state: AgentState):
        query = state['messages'][-1].content
        # Simple keyword search in the graph
        relevant_facts = []
        for u, v, d in graph_manager.graph.edges(data=True):
            if query.lower() in u.lower() or query.lower() in v.lower() or query.lower() in d['relation'].lower():
                relevant_facts.append(f"- {u} {d['relation']} {v} (Fact: {d['fact']})")

        context = "\n".join(relevant_facts) if relevant_facts else "No specific facts found in the knowledge graph."
        return {"context": context}

    def call_model(state: AgentState):
        if state['model_name'] == "groq":
            llm = ChatGroq(api_key=state['api_key'], model="llama3-70b-8192")
        else:
            llm = ChatGoogleGenerativeAI(api_key=state['api_key'], model="gemini-1.5-flash")

        system_message = (
            "You are a helpful assistant that answers questions based on a Knowledge Graph extracted from videos.\n"
            "Use the following context from the Knowledge Graph to answer the user's request.\n"
            "If the context doesn't contain the answer, you can use your general knowledge but mention it's not from the graph.\n\n"
            f"Context from Knowledge Graph:\n{state['context']}"
        )

        messages = [HumanMessage(content=system_message)] + state['messages']
        response = llm.invoke(messages)
        return {"messages": [response]}

    # Define the graph
    workflow = StateGraph(AgentState)
    workflow.add_node("search_graph", search_graph)
    workflow.add_node("call_model", call_model)

    workflow.add_edge(START, "search_graph")
    workflow.add_edge("search_graph", "call_model")
    workflow.add_edge("call_model", END)

    return workflow.compile()

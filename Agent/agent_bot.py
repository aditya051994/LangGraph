"""
Simple LangGraph Agent Chatbot
This script demonstrates a basic agentic AI chatbot using LangGraph for workflow orchestration
and Groq LLM for processing user queries.
"""

from langgraph.graph import StateGraph, START, END  # LangGraph components for building agent workflow
from typing import TypedDict, List  # Type hints for better code clarity
from langchain_groq import ChatGroq  # Groq LLM integration
from langchain.messages import HumanMessage  # Message format for LLM
from dotenv import load_dotenv  # Load environment variables (API keys)
load_dotenv()

# Define the state structure for the agent
# This TypedDict holds the conversation messages that flow through the graph
class AgentState(TypedDict):
    """
    Represents the state/context of the agent.
    - messages: List of HumanMessage objects representing the conversation history
    """
    messages: List[HumanMessage]


# Initialize the LLM (Language Model) from Groq
# This is the AI engine that will process user queries
LLM = ChatGroq(
    model='llama-3.1-8b-instant',  # Groq model to use
    temperature=0.7,  # Controls creativity (0=deterministic, 1=creative)
    max_tokens=512  # Maximum length of response
)

# Node function: Processes the messages and generates AI response
def process(state: AgentState) -> AgentState:
    """
    This function:
    1. Takes the current agent state containing user messages
    2. Sends messages to the LLM for processing
    3. Prints the AI's response
    4. Returns the updated state
    """
    response = LLM.invoke(state['messages'])  # Get LLM response
    print(f'AI: {response.content}')  # Display the AI's answer
    return state  # Return the state (in a real agent, you'd append the response)


# Build the agent workflow graph
graph = StateGraph(AgentState)  # Create a graph with AgentState as the state type
graph.add_node("process", process)  # Add the process node to handle messages
graph.add_edge(START, "process")  # Connect START to process node
graph.add_edge("process", END)  # Connect process node to END
app = graph.compile()  # Compile the graph into an executable application


# Main conversational loop
print("Chat Agent Started (type 'exit' to quit)")
user_input = input("Enter : ")
while user_input != "exit":          
    # Run the compiled graph with the user's input
    result = app.invoke({'messages': [HumanMessage(user_input)]})
    user_input = input("Enter : ")


 

"""
Stateful Chatbot with Conversation Memory
This script demonstrates a more advanced LangGraph agent that maintains conversation history.
Unlike the simple chatbot, this version remembers previous messages in the conversation,
allowing the LLM to provide contextual responses based on the full dialogue history.
"""

from langgraph.graph import StateGraph, START, END  # LangGraph components for workflow
from typing import TypedDict, List, Union  # Type hints for state management
from langchain_groq import ChatGroq  # Groq LLM integration
from langchain.messages import HumanMessage, AIMessage  # Message types for conversation
from dotenv import load_dotenv  # Load environment variables (API keys)
load_dotenv()


# Define the state structure that maintains conversation memory
class AgentState(TypedDict):
    """
    Represents the stateful context of the chatbot.
    - messages: List of all messages (both user and AI) in the conversation
               This maintains the conversation history for context-aware responses
    """
    messages: List[Union[HumanMessage, AIMessage]]


# Initialize the LLM (Language Model) from Groq
# This AI engine will process user queries with full conversation context
LLM = ChatGroq(
    model='llama-3.1-8b-instant',  # Groq model to use
    temperature=0.7,  # Controls creativity (0=deterministic, 1=creative)
    max_tokens=512  # Maximum length of response
)


# Node function: Processes messages with full conversation history
def process(state: AgentState) -> AgentState:
    """
    This node processes the user input with full conversation context:
    1. Takes all accumulated messages (conversation history)
    2. Sends them to the LLM, which considers the full context
    3. Appends the AI response to the message list
    4. Prints the response and current conversation state
    5. Returns the updated state with new message added
    
    KEY DIFFERENCE: Unlike the simple chatbot, this maintains ALL messages,
    allowing the LLM to understand context from previous exchanges.
    """
    response = LLM.invoke(state["messages"])  # LLM sees full conversation history
    state["messages"].append(AIMessage(content=response.content))  # Add AI response to memory
    print(f"\nAI: {response.content}")
    print("CURRENT STATE: ", state["messages"])  # Show accumulated conversation
    return state    


# Build the agent workflow graph
graph = StateGraph(AgentState)  # Create stateful graph with AgentState
graph.add_node("process", process)  # Add process node to handle messages
graph.add_edge(START, "process")  # Connect START to process
graph.add_edge("process", END)  # Connect process to END
app = graph.compile()  # Compile into executable application


# Main conversational loop with memory management
print("\n=== Stateful Chatbot Started (type 'exit' to quit) ===")
conversation_history = []  # Initialize empty conversation history
user_input = input("\nEnter: ")

while user_input != "exit":
    # Add user message to conversation history
    conversation_history.append(HumanMessage(content=user_input))
    
    # Invoke the graph with accumulated conversation history
    # The LLM will see all previous messages and respond contextually
    result = app.invoke({"messages": conversation_history})
    
    # Update conversation_history with the result (includes new AI message)
    conversation_history = result["messages"]
    
    user_input = input("\nEnter: ")

print("\n=== Conversation ended ===")

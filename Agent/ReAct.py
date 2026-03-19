"""
ReAct Agent (Reasoning and Acting) with LangGraph

ReAct is an agentic pattern that combines:
1. REASONING: The LLM thinks through a problem and decides what action to take
2. ACTING: The agent executes tools/functions to get results
3. OBSERVATION: The agent sees the tool results and reasons about next steps

This cycle repeats: Reason → Act → Observe → Reason → ...

This example demonstrates:
- A simple ReAct agent with math tools (add, subtract, multiply)
- The agent decides which tools to call based on the user's request
- Multi-step problem solving (e.g., "Add 40 + 12, then multiply by 6")
- Streaming output to see agent reasoning and actions in real-time
"""

from langgraph.graph import StateGraph, START, END  # LangGraph components for workflow
from typing import TypedDict, Annotated, Sequence  # Type hints for state management
from langchain_groq import ChatGroq  # Groq LLM integration
from langchain.messages import HumanMessage, AIMessage  # Message types for conversation
from langchain_core.messages import BaseMessage  # The foundational class for all message types in LangGraph
from langchain_core.messages import ToolMessage  # Passes data back to LLM after it calls a tool such as the content and the tool_call_id
from langchain_core.messages import SystemMessage  # Message for providing instructions to the LLM
from langgraph.graph.message import add_messages  # Helper to manage message accumulation
from langchain_core.tools import tool  # Decorator to create callable tools
from langgraph.prebuilt import ToolNode  # Prebuilt node for tool execution
from dotenv import load_dotenv  # Load environment variables (API keys)
load_dotenv()


# Initialize the LLM that serves as the agent's brain
# This LLM will decide which tools to call based on user requests
LLM = ChatGroq(
    model='llama-3.1-8b-instant',  # Fast and efficient Groq model
    temperature=0.7,  # Balance between deterministic and creative responses
    max_tokens=512  # Response length limit
)

# Define the state structure that maintains agent context
class AgentState(TypedDict):
    """
    Represents the state of the ReAct agent.
    - messages: Sequence of all messages (user queries, LLM responses, tool results)
               Automatically accumulates messages using add_messages
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]

# Define tools that the agent can use - these are the "actions" in ReAct
# The agent will decide when and how to call these based on the user's request

@tool
def add(a: int, b: int):
    """Addition function - adds two numbers together.
    Use this when you need to add numbers."""
    return a + b

@tool
def subtract(a: int, b: int):
    """Subtraction function - subtracts b from a.
    Use this when you need to subtract numbers."""
    return a - b

@tool
def multiply(a: int, b: int):
    """Multiplication function - multiplies two numbers.
    Use this when you need to multiply numbers."""
    return a * b


# List of all available tools the agent can use
tools = [add, subtract, multiply]

# Bind the tools to the LLM so it knows how to call them
# This allows the LLM to make tool calls in its responses
tool_with_model = LLM.bind_tools(tools)


# Node 1: LLM Reasoning Node
def model_call(state: AgentState) -> AgentState:
    """
    This is the REASONING step in ReAct.
    
    The LLM:
    1. Sees all previous messages (user query, tool results, etc.)
    2. Reasons about what to do next
    3. Decides whether to:
       - Call a tool (Act)
       - Provide a final answer
    
    Args:
        state: The current agent state with all messages
        
    Returns:
        Updated state with the LLM's response (which may include tool calls)
    """
    # System prompt instructs the LLM on how to behave
    system_prompt = SystemMessage(
        content="You are my AI assistant, please answer my query to the best of your ability."
    )
    
    # Call the LLM with all accumulated messages
    response = LLM.invoke([system_prompt] + state["messages"])
    
    return {"messages": [response]}


# Routing Logic: Decide whether to continue acting or end
def should_continue(state: AgentState):
    """
    Routing function that determines the next step in the ReAct loop.
    
    Decision Logic:
    - If the last message contains tool_calls → continue to tool execution
    - If no tool_calls → LLM provided final answer → end
    
    This creates the ReAct loop:
    Reason → (if needs to act) → Execute Tools → Observe → Reason again → ...
    
    Returns:
        "continue": If tool calls are present (go to tools node)
        "end": If no tool calls (final answer provided - go to END)
    """
    messages = state["messages"]
    last_message = messages[-1]
    
    # Check if the LLM wants to call any tools
    if not last_message.tool_calls:
        return "end"  # No more tools to call - agent is done
    else:
        return "continue"  # Tools to call - continue the loop


# Build the ReAct Agent Workflow Graph
print("\n" + "="*60)
print("Building ReAct Agent Workflow")
print("="*60)

graph = StateGraph(AgentState)  # Create graph with AgentState

# Add the reasoning node (where LLM decides what to do)
graph.add_node("our_agent", model_call)

# Create and add the tool execution node (where actions happen)
# ToolNode automatically executes the tools and formats their outputs
tool_node = ToolNode(tools=tools)
graph.add_node("tools", tool_node)

# Set entry point - ReAct always starts with reasoning
graph.set_entry_point("our_agent")

# Add conditional edges from reasoning node
# Logic: Check if LLM wants to call tools (using should_continue function)
graph.add_conditional_edges(
    "our_agent",
    should_continue,
    {
        "continue": "tools",  # If tools needed → execute tools
        "end": END,  # If no tools → finish
    },
)

# After tool execution, loop back to reasoning with tool results
# This enables the observe-reason loop
graph.add_edge("tools", "our_agent")

# Compile graph into an executable application
app = graph.compile()
print("ReAct Agent compiled and ready!\n")

# Utility function to display agent streaming output
def print_stream(stream):
    """
    Prints the streaming output from the agent in a readable format.
    
    Shows:
    - LLM reasoning and decisions
    - Tool calls made
    - Tool results
    - Final answer
    
    stream_mode="values" returns the full state after each step,
    so we can see the progression of the agent's thinking.
    """
    for s in stream:
        message = s["messages"][-1]  # Get the last message
        if isinstance(message, tuple):
            print(message)  # Print tuple messages directly
        else:
            message.pretty_print()  # Pretty print message objects


# Example: Multi-step problem requiring reasoning and tool use
print("="*60)
print("Running ReAct Agent")
print("="*60)

# This query requires the agent to:
# 1. Reason about the math problem
# 2. Call add(40, 12) → get 52
# 3. Call multiply(52, 6) → get 312
# 4. Also handle the joke request (non-mathematical)
inputs = {
    "messages": [
        ("user", "Add 40 + 12 and then multiply the result by 6. Also tell me a joke please.")
    ]
}

# Stream the agent's execution to see reasoning and actions in real-time
print("\nAgent Execution:")
print("-"*60)
print_stream(app.stream(inputs, stream_mode="values"))
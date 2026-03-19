"""
Retrieval-Augmented Generation (RAG) Agent with LangGraph

This script implements an intelligent RAG system that:
1. Loads and processes a PDF document (LLM2024.pdf)
2. Creates embeddings and stores them in a vector database (FAISS)
3. Provides a retrieval tool to the LLM to search documents
4. Uses LangGraph to orchestrate an agentic workflow where:
   - The LLM can decide whether to call the retrieval tool
   - Tool results are fed back to the LLM for further processing
   - This loop continues until the LLM provides a final answer

This combines the power of:
- Large Language Models (for reasoning and language understanding)
- RAG (for grounding responses in actual documents)
- Agentic workflows (for dynamic tool use and iteration)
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
from langchain_community.document_loaders import PyPDFLoader  # PDF document loader
load_dotenv()

from langchain_community.vectorstores import FAISS  # Vector database for storing embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter  # Split documents into chunks
from langchain_community.embeddings import HuggingFaceEmbeddings  # Generate embeddings for documents

# Initialize the LLM that will serve as the agent's brain
LLM = ChatGroq(
    model='llama-3.1-8b-instant',  # Fast and efficient Groq model
    temperature=0.7,  # Balance between deterministic and creative responses
    max_tokens=512  # Response length limit
)

# STEP 1: Load and process PDF document
print("Loading PDF document...")
doc_loader = PyPDFLoader('C:\Gen-Agent-AI\LangGraph\Data\LLM2024.pdf').lazy_load()

# STEP 2: Split documents into manageable chunks
# chunk_size=1000: Each chunk is up to 1000 characters
# chunk_overlap=200: Chunks overlap by 200 chars to maintain context at boundaries
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
doc_split = text_splitter.split_documents(doc_loader)
print(f"Document split into chunks")

# STEP 3: Create embeddings and store in vector database (FAISS)
# This converts text chunks into numerical vectors for similarity search
vectorstore = FAISS.from_documents(
    documents=doc_split,
    embedding=HuggingFaceEmbeddings()  # Uses HuggingFace's embedding model
)
print("Vector store created")

# STEP 4: Create a retriever to search the vector store
# search_type="similarity": Finds documents most similar to query
# search_kwargs={"k": 2}: Returns top 2 most relevant documents
retriver = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 2})

# STEP 5: Define a tool that the LLM can call to retrieve information
@tool
def retriver_tool(query: str) -> str:
    """
    Retriever tool that searches the LLM-2024 PDF document.
    The LLM can call this tool whenever it needs to look up information.
    
    Args:
        query: The user's question or search terms
        
    Returns:
        Relevant document chunks from the PDF or a "not found" message
    """
    docs = retriver.invoke(query)  # Retrieve similar documents from vector store
    
    if not docs:
        return "I found no relevant document"
    
    # Format retrieved documents for readability
    result = []
    for i, doc in enumerate(docs):
        result.append(f"Document {i+1}:\n {doc.page_content}")
    
    return "\n\n".join(result)

# STEP 6: Bind the tool to the LLM
tools = [retriver_tool]  # List of tools available to the LLM
LLM_with_Tool = LLM.bind_tools(tools)  # LLM now knows how to call these tools

# STEP 7: Define the agent state structure
class AgentState(TypedDict):
    """
    Represents the state of the RAG agent.
    - messages: Annotated sequence of messages (automatically accumulates messages using add_messages)
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]

# STEP 8: Define routing logic to decide whether to continue or stop
def should_continue(state: AgentState):
    """
    Determines if the agent should continue by checking if the LLM wants to call tools.
    
    Returns:
        True: If the last message contains tool calls (go to retriever_agent node)
        False: If no tool calls (go to END)
    """
    result = state['messages'][-1]
    return hasattr(result, 'tool_calls') and len(result.tool_calls) > 0

# STEP 9: Define system prompt to instruct the LLM behavior
system_prompt = """
You are an intelligent AI assistant who answers questions about LLM based on the PDF document loaded into your knowledge base.
Use the retriever tool available to answer questions about data. You can make multiple calls if needed.
If you need to look up some information before asking a follow up question, you are allowed to do that!
Please always cite the specific parts of the documents you use in your answers.
"""

# Create dictionary of tools for easy access during execution
tools_dict = {our_tool.name: our_tool for our_tool in tools}  # Converts tool list to dict


# STEP 10: Define the LLM node - where the LLM reasons and potentially calls tools
def call_llm(state: AgentState) -> AgentState:
    """
    Calls the LLM with the current conversation state.
    
    Process:
    1. Get all accumulated messages from state
    2. Prepend the system prompt with instructions
    3. Send to LLM (which may decide to call a retriever tool)
    4. Return the LLM's response (which may include tool_calls)
    """
    messages = list(state['messages'])
    messages = [SystemMessage(content=system_prompt)] + messages  # Add system instructions
    message = LLM_with_Tool.invoke(messages)  # LLM responds (may include tool calls)
    return {'messages': [message]}

# STEP 11: Define the tool node - executes tool calls from the LLM
def take_action(state: AgentState) -> AgentState:
    """
    Executes the tool calls that the LLM decided to make.
    
    Process:
    1. Extract tool calls from the last LLM message
    2. For each tool call:
       - Validate the tool exists
       - Call the retriever tool with the query
       - Get relevant document chunks
    3. Create ToolMessage with the results
    4. Return messages so the LLM can see the results
    
    This creates the feedback loop: LLM → calls tool → sees results → LLM processes results
    """
    tool_calls = state['messages'][-1].tool_calls
    results = []
    
    for t in tool_calls:
        print(f"\nCalling Tool: {t['name']} with query: {t['args'].get('query', 'No query provided')}")
        
        # Validate that the tool exists
        if t['name'] not in tools_dict:
            print(f"\nTool: {t['name']} does not exist.")
            result = "Incorrect Tool Name, Please Retry and Select tool from List of Available tools."
        else:
            # Execute the tool and get results
            result = tools_dict[t['name']].invoke(t['args'].get('query', ''))
            print(f"Result length: {len(str(result))}")
        
        # Create a ToolMessage with the results to send back to LLM
        results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))
    
    print("\nTools Execution Complete. Back to the model!")
    return {'messages': results}

# STEP 12: Build the agentic workflow graph
print("\nBuilding RAG Agent workflow...")
graph = StateGraph(AgentState)

# Add nodes to the graph
graph.add_node("llm", call_llm)  # Node where LLM reasons and calls tools
graph.add_node("retriever_agent", take_action)  # Node that executes tool calls

# Add conditional edges: LLM decides whether to call tools or end
# If should_continue returns True → go to retriever_agent
# If should_continue returns False → go to END
graph.add_conditional_edges(
    "llm",
    should_continue,
    {True: "retriever_agent", False: END}
)

# After tool execution, go back to LLM with tool results
# This creates the agentic loop: LLM → Tool → LLM → Tool → ... until done
graph.add_edge("retriever_agent", "llm")

# Set the entry point of the graph
graph.set_entry_point("llm")

# Compile the graph into an executable application
rag_agent = graph.compile()
print("RAG Agent compiled and ready!")


# STEP 13: Main interactive loop
def running_agent():
    """
    Interactive RAG agent loop.
    
    For each user query:
    1. Convert input to HumanMessage
    2. Invoke the RAG agent (which may iterate multiple times)
    3. Extract and display the final answer
    
    The agent will:
    - Call the retriever tool if needed to find relevant documents
    - Process the retrieved information
    - Provide a final answer grounded in the documents
    """
    print("\n" + "="*60)
    print("RAG AGENT - Document QA System")
    print("="*60)
    print("Ask questions about the LLM2024.pdf document.")
    print("Type 'exit' or 'quit' to end the conversation.\n")
    
    while True:
        user_input = input("\nYour question: ")
        
        # Exit condition
        if user_input.lower() in ['exit', 'quit']:
            print("\nGoodbye!")
            break
        
        # Convert user input to HumanMessage and invoke agent
        messages = [HumanMessage(content=user_input)]
        
        print("\nProcessing your question...")
        result = rag_agent.invoke({"messages": messages})
        
        # Extract and display the final answer from the last message
        print("\n" + "="*60)
        print("ANSWER:")
        print("="*60)
        print(result['messages'][-1].content)
        print("="*60)


# Run the interactive RAG agent
if __name__ == "__main__":
    running_agent()
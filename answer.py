from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, START, END
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_openai import ChatOpenAI 
import operator

# --- 1. Define the Shared Memory (State) ---
class ResearchState(TypedDict):
    topic: str
    sub_queries: List[str]
    # operator.add ensures new searches are appended, not overwritten
    research_results: Annotated[list, operator.add] 
    evaluation: str # "sufficient" or "vague"
    final_report: str

# --- 2. Initialize Tools & LLM ---
llm = ChatOpenAI(model="gpt-4o", temperature=0)
search_tool = TavilySearchResults(max_results=3)

# --- 3. Define the Nodes (The Workflow Steps) ---

def planner_node(state: ResearchState):
    """Step 1: Breaks the topic into specific sub-questions."""
    # In a full build, you'd prompt the LLM to generate these based on state["topic"]
    queries = [
        f"{state['topic']} 2026 market leaders", 
        f"{state['topic']} latest technical breakthroughs"
    ]
    return {"sub_queries": queries}

def researcher_node(state: ResearchState):
    """Step 2: Uses Tavily to search the live web."""
    new_results = []
    for query in state["sub_queries"]:
        search_output = search_tool.invoke({"query": query})
        new_results.append(str(search_output))
    return {"research_results": new_results}

def critic_node(state: ResearchState):
    """Step 3: Evaluates the gathered data."""
    # In a full build, prompt the LLM to review state["research_results"]
    # We'll use a simple length check here as a placeholder for LLM logic
    results_length = len(str(state.get("research_results", [])))
    
    if results_length > 1000:
        return {"evaluation": "sufficient"}
    else:
        # If vague, generate a new angle to search
        print("Data too vague. Initiating targeted re-search...")
        return {"evaluation": "vague", "topic": [f"{state['topic']} deep dive analysis"]}

def summarizer_node(state: ResearchState):
    """Step 4: Synthesizes the final report."""
    # You would pass state["research_results"] to the LLM to write the report here
    report = f"Structured Report on {state['topic']}. Sources compiled: {len(state['research_results'])}"
    return {"final_report": report}

# --- 4. Define the Agentic Routing Logic ---

def route_critique(state: ResearchState):
    """This function controls the reasoning loop."""
    if state["evaluation"] == "sufficient":
        return "summarizer"
    return "researcher" # The loop: sends the agent back to search again

# --- 5. Build and Compile the Graph ---
builder = StateGraph(ResearchState)

# Add the nodes to the graph
builder.add_node("planner", planner_node)
builder.add_node("researcher", researcher_node)
builder.add_node("critic", critic_node)
builder.add_node("summarizer", summarizer_node)

# Connect the standard flow
builder.add_edge(START, "planner")
builder.add_edge("planner", "researcher")
builder.add_edge("researcher", "critic")

# Add the conditional reasoning loop
builder.add_conditional_edges(
    "critic",
    route_critique,
    {
        "summarizer": "summarizer", # Path A: Move to final step
        "researcher": "researcher"  # Path B: Loop back to search
    }
)
builder.add_edge("summarizer", END)

# Compile the agent
trend_watcher = builder.compile()

# --- 6. Run the Agent ---
if __name__ == "__main__":
    initial_state = {"topic": "The current state of Solid-State Batteries in 2026"}
    final_state = trend_watcher.invoke(initial_state)
    print("\n--- FINAL OUTPUT ---")
    print(final_state["final_report"])
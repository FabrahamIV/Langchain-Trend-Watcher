import datetime
from dotenv import load_dotenv
from typing import TypedDict, Annotated, List
from langchain_google_genai import GoogleGenerativeAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

load_dotenv()

# --- 1. Define the Shared Memory (State) ---
class ResearchState(TypedDict):
    topic: str
    # operator.add ensures new searches are appended, not overwritten
    research_results: Annotated[list, lambda x, y: (x + y)[-5:]]
    evaluation: str # "sufficient" or "vague"
    final_report: str


# --- 2. Initialize Tools & LLM ---
llm = GoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
search_tool = TavilySearchResults(max=2)

# def prepare_input(state: ResearchState):
#     # This function takes the raw string and returns a dictionary 
#     # that matches the input variables of your next step.
#     return {
#         "question": state["topic"].strip().lower(),
#         "time": datetime.now().strftime("%H:%M:%S"),
#         "language": "English"
#     }

# --- 3. Define the Nodes (The Workflow Steps) ---
def get_query_node(state: ResearchState):
    """Step 1: Get Query From User."""
    query = state['topic']
    # Logic: Clean the query or prepare it for the LLM
    print(f"--- Processing Query: {query} ---")
    return {"topic": query.strip().capitalize()}


def researcher_node(state: ResearchState):
    """Step 2: Uses Tavily to search the live web."""
    search_output = search_tool.invoke(state['topic'])
    return {"research_results": search_output}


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

def summarize_node(state: ResearchState):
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
builder = StateGraph[ResearchState, None, ResearchState, ResearchState](ResearchState)

# Add the nodes to the graph
builder.add_node("get_query", get_query_node)
builder.add_node("researcher", researcher_node)
builder.add_node("critic", critic_node)
builder.add_node("summarize", summarize_node)

# Connect the standard flow
builder.add_edge(START, "planner")
builder.add_edge("get_query", "researcher")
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

if __name__ == "__main__":
    initial_state = {"topic": input("What is your question? ")}
    final_state = search_tool.invoke(initial_state)
    print("\n--- FINAL OUTPUT ---")
    print(final_state["final_report"])
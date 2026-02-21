from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langchain_google_genai import GoogleGenerativeAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

load_dotenv()

# --- 1. Define the Shared Memory (State) ---
class ResearchState(TypedDict, total=False):
    topic: str
    # operator.add ensures new searches are appended, not overwritten
    research_results: Annotated[list, lambda x, y: (x + y)[-5:]]
    evaluation: str  # "sufficient" or "vague"
    final_report: str
    research_rounds: int  # retry cap for critic -> researcher loop


# --- 2. Initialize Tools & LLM ---
llm = GoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
search_tool = TavilySearchResults(max_results=2)

NORMALIZE_TOPIC_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a research assistant. Normalize the user's topic into a single clear, concise search query. Output only the query, nothing else."),
    ("human", "{topic}"),
])
CRITIC_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You evaluate whether the following research results contain enough substantive information to write a short report. Reply with exactly one word: sufficient or vague."),
    ("human", "Topic: {topic}\n\nResearch results:\n{results}"),
])
SUMMARIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You write brief, factual reports. Based on the research results below, write a short structured report (a few paragraphs) on the topic. Use only the information provided."),
    ("human", "Topic: {topic}\n\nResearch results:\n{results}"),
])

# --- 3. Define the Nodes (The Workflow Steps) ---
def get_query_node(state: ResearchState):
    """Step 1: Get query from user and normalize via LLM."""
    query = (state.get("topic") or "").strip()
    print(f"--- Processing Query: {query} ---")
    if not query:
        return {"topic": "", "research_rounds": 0}
    chain = NORMALIZE_TOPIC_PROMPT | llm
    response = chain.invoke({"topic": query})
    topic = (response.content if hasattr(response, "content") else str(response)).strip()
    return {"topic": topic or query.capitalize(), "research_rounds": 0}


def researcher_node(state: ResearchState):
    """Step 2: Uses Tavily to search the live web."""
    search_output = search_tool.invoke({"query": state["topic"]})
    rounds = state.get("research_rounds", 0) + 1
    return {"research_results": [str(search_output)], "research_rounds": rounds}


def critic_node(state: ResearchState):
    """Step 3: LLM evaluates whether gathered data is sufficient."""
    results = state.get("research_results", [])
    results_text = "\n".join(str(r) for r in results) if results else ""
    topic = state.get("topic", "")
    # Retry cap: after 2 researcher runs, stop looping
    if state.get("research_rounds", 0) >= 2:
        return {"evaluation": "sufficient"}
    chain = CRITIC_PROMPT | llm
    response = chain.invoke({"topic": topic, "results": results_text[:8000]})
    verdict = (response.content if hasattr(response, "content") else str(response)).strip().lower()
    if "sufficient" in verdict:
        return {"evaluation": "sufficient"}
    print("Data too vague. Initiating targeted re-search...")
    return {"evaluation": "vague", "topic": f"{topic} deep dive analysis"}

def summarize_node(state: ResearchState):
    """Step 4: LLM synthesizes the final report from research results."""
    results = state.get("research_results", [])
    results_text = "\n".join(str(r) for r in results) if results else ""
    topic = state.get("topic", "")
    chain = SUMMARIZE_PROMPT | llm
    response = chain.invoke({"topic": topic, "results": results_text[:12000]})
    report = response.content if hasattr(response, "content") else str(response)
    return {"final_report": report.strip() or f"Report on {topic}. Sources: {len(results)}."}

# --- 4. Define the Agentic Routing Logic ---

def route_critique(state: ResearchState):
    """This function controls the reasoning loop."""
    if state.get("evaluation") == "sufficient":
        return "summarize"
    return "researcher"

# --- 5. Build and Compile the Graph ---
builder = StateGraph(ResearchState)

# Add the nodes to the graph
builder.add_node("get_query", get_query_node)
builder.add_node("researcher", researcher_node)
builder.add_node("critic", critic_node)
builder.add_node("summarize", summarize_node)

# Connect the standard flow
builder.add_edge(START, "get_query")
builder.add_edge("get_query", "researcher")
builder.add_edge("researcher", "critic")

# Add the conditional reasoning loop
builder.add_conditional_edges(
    "critic",
    route_critique,
    {"summarize": "summarize", "researcher": "researcher"},
)
builder.add_edge("summarize", END)

# Compile the agent
trend_watcher = builder.compile()

if __name__ == "__main__":
    initial_state = {"topic": input("What is your question? ")}
    final_state = trend_watcher.invoke(initial_state)
    print("\n--- FINAL OUTPUT ---")
    print(final_state["final_report"])
from app.graph import app_graph

config = {"configurable": {"thread_id": "test_telemetry_thread"}}
inputs = {
    "question": "What is Hayden Smith's availability?",
    "generation": "",
    "documents": [],
    "loop_count": 0,
    "web_search": "no",
    "steps": [],
    "grader_results": [],
    "critique": "",
    "user_override": "",
    "next_action": "",
    "history": [],
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_cost": 0.0,
    "latency": 0.0
}

# Run the graph
events = app_graph.stream(inputs, config=config)
for event in events:
    pass

state = app_graph.get_state(config).values
print("State prompt_tokens:", state.get("prompt_tokens"))
print("State completion_tokens:", state.get("completion_tokens"))
print("State total_cost:", state.get("total_cost"))
print("State latency:", state.get("latency"))

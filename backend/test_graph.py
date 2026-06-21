import sys
import io

# Fix encoding issue on Windows console
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from app.graph import app_graph

def run_test(question: str):
    print("=" * 60)
    print(f"RUNNING AGENT TEST FOR QUERY: '{question}'")
    print("=" * 60)
    
    config = {"configurable": {"thread_id": "test_thread"}}
    
    # Initialize graph state
    inputs = {
        "question": question,
        "generation": "",
        "documents": [],
        "loop_count": 0,
        "web_search": "no",
        "steps": [],
        "grader_results": [],
        "critique": "",
        "user_override": "",
        "next_action": "",
        "history": []
    }
    
    try:
        active = True
        current_inputs = inputs
        
        while active:
            # Run stream
            event_occurred = False
            for event in app_graph.stream(current_inputs, config=config):
                event_occurred = True
                for node_name, state in event.items():
                    print(f"\n[Completed Node: {node_name}]")
                    # Print grader results if they just got updated
                    if "grader_results" in state and state["grader_results"]:
                        latest_grader = state["grader_results"][-1]
                        print(f"  Critic Verdict ({latest_grader['step']}): {latest_grader['verdict']}")
                        if latest_grader.get('details'):
                            print(f"  Critic Details: {latest_grader['details']}")
                        if latest_grader.get('critique'):
                            print(f"  Critic Critique: {latest_grader['critique']}")
                    
                    # Print document retrieval count
                    if "documents" in state:
                        print(f"  Documents in context: {len(state['documents'])}")
                        
                    # Print steps log
                    if "steps" in state:
                        print(f"  Current path trace: {state['steps']}")
            
            # Check state
            state_snapshot = app_graph.get_state(config)
            if state_snapshot.next:
                # Interrupted! Let's check loop count and critique to see if we should auto-resume
                loop_count = state_snapshot.values.get("loop_count", 0)
                critique = state_snapshot.values.get("critique", "")
                
                if loop_count == 0 or not critique:
                    print(f"\n[Interrupt Node: {state_snapshot.next}] -> Auto-resuming...")
                    current_inputs = None
                else:
                    print(f"\n[Interrupt Node: {state_snapshot.next}] -> Critique feedback loop detected!")
                    print(f"Critique: {critique}")
                    print("Simulation: injecting user override guidance...")
                    # Update state with simulation override
                    app_graph.update_state(config, {"user_override": "Please double check the context carefully and rewrite without any extra details."})
                    current_inputs = None
            else:
                active = False
                
        # Finally retrieve the compiled state and print the generation
        final_state = app_graph.get_state(config).values
        print("\n" + "=" * 60)
        print("FINAL RESULTS")
        print("=" * 60)
        print(f"User Query: {question}")
        print(f"Final Path Trace: {final_state.get('steps', [])}")
        print(f"Number of LLM Loops: {final_state.get('loop_count', 0)}")
        print(f"Generated Response:\n{final_state.get('generation', '')}")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nERROR RUNNING GRAPH: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    query = "What is the capital of France?"
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    run_test(query)


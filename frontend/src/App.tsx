import { useState, useEffect } from "react";
import { DocumentManager } from "./components/DocumentManager";
import type { DocumentInfo } from "./components/DocumentManager";
import { ChatInterface } from "./components/ChatInterface";
import type { Message } from "./components/ChatInterface";
import { VisualGraph } from "./components/VisualGraph";
import { KnowledgeGraphViewer } from "./components/KnowledgeGraph";
import "./App.css";

const API_URL = "http://localhost:8000";

function App() {
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [messages, setMessages] = useState<Message[]>([]);
  const [isLoading, setIsLoading] = useState(false);

  // Active execution state (binds to the visual graph canvas)
  const [activeNode, setActiveNode] = useState<string | null>(null);
  const [currentSteps, setCurrentSteps] = useState<string[]>([]);
  const [currentGraderResults, setCurrentGraderResults] = useState<any[]>([]);

  // Immersive state upgrades
  const [activeRightTab, setActiveRightTab] = useState<"execution" | "knowledge">("execution");
  const [retrievedChunks, setRetrievedChunks] = useState<any[]>([]);
  const [naiveResponse, setNaiveResponse] = useState<string>("");
  const [naiveDocuments, setNaiveDocuments] = useState<any[]>([]);
  const [naiveGraderResults, setNaiveGraderResults] = useState<any[]>([]);
  const [compareMode, setCompareMode] = useState<boolean>(false);
  const [soundEnabled, setSoundEnabled] = useState<boolean>(false);

  // Time travel rewind modal states
  const [isRewindModalOpen, setIsRewindModalOpen] = useState<boolean>(false);
  const [rewindNode, setRewindNode] = useState<string | null>(null);
  const [rewindQuestion, setRewindQuestion] = useState<string>("");
  const [rewindGeneration, setRewindGeneration] = useState<string>("");
  const [rewindUserOverride, setRewindUserOverride] = useState<string>("");

  // Persistent thread session ID
  const [threadId, setThreadId] = useState<string>(() => {
    const saved = localStorage.getItem("rag_thread_id");
    if (saved) return saved;
    const newId = `thread_${Math.random().toString(36).substring(2, 11)}`;
    localStorage.setItem("rag_thread_id", newId);
    return newId;
  });

  // Interactive citation hovered source tracker
  const [hoveredSource, setHoveredSource] = useState<string | null>(null);

  // Critique steering parameters
  const [isPaused, setIsPaused] = useState(false);
  const [currentCritique, setCurrentCritique] = useState("");
  const [steerPrompt, setSteerPrompt] = useState("");

  // Load indexed documents on startup
  useEffect(() => {
    fetchDocuments();
  }, []);

  const fetchDocuments = async () => {
    try {
      const response = await fetch(`${API_URL}/documents`);
      if (response.ok) {
        const data = await response.json();
        setDocuments(data);
      }
    } catch (error) {
      console.error("Failed to fetch documents:", error);
    }
  };

  const handleNewSession = () => {
    if (isLoading) return;
    const newId = `thread_${Math.random().toString(36).substring(2, 11)}`;
    localStorage.setItem("rag_thread_id", newId);
    setThreadId(newId);
    setMessages([]);
    setActiveNode(null);
    setCurrentSteps([]);
    setCurrentGraderResults([]);
    setIsPaused(false);
    setCurrentCritique("");
    setSteerPrompt("");
    setRetrievedChunks([]);
    setNaiveResponse("");
    setNaiveDocuments([]);
    setNaiveGraderResults([]);
  };

  const startStream = (queryText?: string) => {
    setIsLoading(true);
    setIsPaused(false);
    setCurrentCritique("");
    setActiveNode("retrieve");

    // If starting a brand new user query, reset trace variables
    if (queryText) {
      setCurrentSteps(["retrieve"]);
      setCurrentGraderResults([]);
      setRetrievedChunks([]);
      setNaiveResponse("");
      setNaiveDocuments([]);
      setNaiveGraderResults([]);
    }

    const url = queryText 
      ? `${API_URL}/chat/stream?question=${encodeURIComponent(queryText)}&thread_id=${threadId}`
      : `${API_URL}/chat/stream?thread_id=${threadId}`;

    const eventSource = new EventSource(url);

    let finalAnswer = "";
    let accumulatedSteps = queryText ? ["retrieve"] : [...currentSteps];
    let accumulatedGraderResults = queryText ? [] : [...currentGraderResults];
    let promptTokens = 0;
    let completionTokens = 0;
    let totalCost = 0.0;
    let latency = 0.0;

    let localNaiveText = queryText ? "" : naiveResponse;
    let localNaiveDocs: any[] = queryText ? [] : naiveDocuments;
    let localNaiveGrader: any[] = queryText ? [] : naiveGraderResults;

    eventSource.addEventListener("node_complete", (event: any) => {
      try {
        const data = JSON.parse(event.data);
        const node = data.node;
        const state = data.state;

        setActiveNode(node);
        
        if (node && !accumulatedSteps.includes(node)) {
          accumulatedSteps.push(node);
        }

        if (state.steps && state.steps.length > 0) {
          state.steps.forEach((s: string) => {
            if (s.startsWith("refined_query:") && !accumulatedSteps.includes(s)) {
              accumulatedSteps.push(s);
            }
          });
        }

        setCurrentSteps([...accumulatedSteps]);

        if (state.grader_results && state.grader_results.length > 0) {
          state.grader_results.forEach((res: any) => {
            const exists = accumulatedGraderResults.some(
              g => g.step === res.step && g.verdict === res.verdict && g.details === res.details
            );
            if (!exists) {
              accumulatedGraderResults.push(res);
            }
          });
          setCurrentGraderResults([...accumulatedGraderResults]);
        }

        if (state.documents && state.documents.length > 0) {
          setRetrievedChunks(state.documents);
        }

        if (state.generation) {
          finalAnswer = state.generation;
          
          if (!localNaiveText) {
            localNaiveText = state.generation;
            localNaiveDocs = state.documents || [];
            localNaiveGrader = state.grader_results || accumulatedGraderResults || [];
            
            setNaiveResponse(localNaiveText);
            setNaiveDocuments(localNaiveDocs);
            setNaiveGraderResults(localNaiveGrader);
          }
        }

        // Capture telemetry
        if (state.prompt_tokens !== undefined) promptTokens = state.prompt_tokens;
        if (state.completion_tokens !== undefined) completionTokens = state.completion_tokens;
        if (state.total_cost !== undefined) totalCost = state.total_cost;
        if (state.latency !== undefined) latency = state.latency;

      } catch (err) {
        console.error("Error parsing stream node:", err);
      }
    });

    eventSource.addEventListener("paused", (event: any) => {
      try {
        const data = JSON.parse(event.data);
        setIsPaused(true);
        setIsLoading(false);
        setCurrentCritique(data.critique || "Groundedness check failed.");
        
        if (data.steps) {
          setCurrentSteps(data.steps);
        }
        if (data.grader_results) {
          setCurrentGraderResults(data.grader_results);
        }
      } catch (err) {
        console.error("Error parsing paused event details:", err);
      }
      eventSource.close();
    });

    eventSource.addEventListener("complete", () => {
      eventSource.close();
      setIsLoading(false);
      setIsPaused(false);
      setActiveNode(null);

      if (!accumulatedSteps.includes("end")) {
        accumulatedSteps.push("end");
      }
      setCurrentSteps([...accumulatedSteps]);

      const assistantMsg: Message = {
        id: `assistant-${Date.now()}`,
        sender: "assistant",
        text: finalAnswer || "I was unable to retrieve context or generate a validated answer.",
        steps: accumulatedSteps,
        graderResults: accumulatedGraderResults,
        promptTokens,
        completionTokens,
        totalCost,
        latency,
        naiveText: localNaiveText || finalAnswer || "I was unable to retrieve context or generate a validated answer.",
        naiveDocuments: localNaiveDocs,
        naiveGraderResults: localNaiveGrader
      };
      
      setMessages(prev => [...prev, assistantMsg]);
    });

    eventSource.addEventListener("error", (event: any) => {
      console.error("SSE stream error:", event);
      eventSource.close();
      setIsLoading(false);
      setIsPaused(false);
      setActiveNode(null);

      let errMsgText = "An error occurred in the agent execution cycle.";
      if (event.data) {
        try {
          const errData = JSON.parse(event.data);
          if (errData.error) errMsgText = `Agent Error: ${errData.error}`;
        } catch {}
      }

      const assistantMsg: Message = {
        id: `assistant-${Date.now()}`,
        sender: "assistant",
        text: errMsgText,
        steps: accumulatedSteps,
        graderResults: accumulatedGraderResults,
        promptTokens,
        completionTokens,
        totalCost,
        latency,
        naiveText: localNaiveText || finalAnswer || errMsgText,
        naiveDocuments: localNaiveDocs,
        naiveGraderResults: localNaiveGrader
      };
      setMessages(prev => [...prev, assistantMsg]);
    });
  };

  const handleSendMessage = (text: string) => {
    if (isLoading || isPaused) return;

    const userMsg: Message = {
      id: `user-${Date.now()}`,
      sender: "user",
      text: text,
      steps: [],
      graderResults: []
    };
    
    setMessages(prev => [...prev, userMsg]);
    startStream(text);
  };

  const handleSteerSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!steerPrompt.trim()) return;

    setIsLoading(true);
    setIsPaused(false);

    try {
      const response = await fetch(`${API_URL}/chat/steer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          thread_id: threadId,
          steer_prompt: steerPrompt.trim()
        })
      });

      if (!response.ok) {
        throw new Error("Failed to inject steering override");
      }

      setSteerPrompt("");
      // Resume connection
      startStream();

    } catch (err: any) {
      alert(`Error submitting steer overrides: ${err.message}`);
      setIsLoading(false);
      setIsPaused(true);
    }
  };

  const handleAutoCorrect = () => {
    setIsLoading(true);
    setIsPaused(false);
    // Resume without user_override (auto-corrections)
    startStream();
  };

  const handleSelectMessage = (msg: Message) => {
    setActiveNode(null);
    setCurrentSteps(msg.steps);
    setCurrentGraderResults(msg.graderResults);
  };

  const handleRewindNodeClick = (nodeId: string) => {
    if (isLoading) return;
    
    setRewindNode(nodeId);
    setRewindQuestion(messages[messages.length - 2]?.text || messages[messages.length - 1]?.text || "");
    setRewindGeneration(messages.find(m => m.sender === "assistant")?.text || "");
    setRewindUserOverride("");
    setIsRewindModalOpen(true);
  };

  const handleRewindSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!rewindNode) return;

    setIsLoading(true);
    setIsRewindModalOpen(false);

    try {
      const stateUpdate: any = {
        question: rewindQuestion,
        generation: rewindGeneration,
        critique: currentCritique,
        user_override: rewindUserOverride.trim()
      };

      const response = await fetch(`${API_URL}/chat/rewind`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          thread_id: threadId,
          node_name: rewindNode,
          state_update: stateUpdate
        })
      });

      if (!response.ok) {
        throw new Error("Failed to rewind state");
      }

      // Rollback current steps to the rewound node
      const idx = currentSteps.indexOf(rewindNode);
      if (idx !== -1) {
        setCurrentSteps(currentSteps.slice(0, idx + 1));
      } else {
        setCurrentSteps([rewindNode]);
      }

      // Resume execution
      startStream();
    } catch (err: any) {
      alert(`Error rewinding: ${err.message}`);
      setIsLoading(false);
    }
  };

  return (
    <div className="app-container">
      {/* Sidebar - Document Manager */}
      <aside className="sidebar">
        <div className="brand" style={{ justifyContent: "space-between", width: "100%", gap: "8px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
            <div className="brand-logo">↺</div>
            <div className="brand-text">
              <h1>Self-Healing RAG</h1>
              <span>LangGraph Agent</span>
            </div>
          </div>
          <button 
            onClick={handleNewSession}
            style={{
              background: "rgba(255, 255, 255, 0.05)",
              border: "1px solid var(--border-color)",
              color: "var(--text-secondary)",
              padding: "6px 10px",
              borderRadius: "6px",
              fontSize: "11px",
              cursor: "pointer",
              transition: "all var(--transit-fast)"
            }}
            title="Start a fresh session"
          >
            New Session
          </button>
        </div>
        
        <DocumentManager 
          documents={documents}
          onUploadSuccess={fetchDocuments}
          onDeleteSuccess={fetchDocuments}
          apiUrl={API_URL}
          hoveredSource={hoveredSource}
          retrievedChunks={retrievedChunks}
          graderResults={currentGraderResults}
          onSuggestedQueryClick={handleSendMessage}
        />
      </aside>

      {/* Main split dashboard view */}
      <main className="dashboard-main">
        {/* Left pane - Chat Interface */}
        <section style={{ height: "100%", overflow: "hidden" }}>
          <ChatInterface 
            messages={messages}
            onSendMessage={handleSendMessage}
            isLoading={isLoading}
            activeNode={activeNode}
            onSelectMessage={handleSelectMessage}
            onCitationHover={setHoveredSource}
            isPaused={isPaused}
            currentCritique={currentCritique}
            steerPrompt={steerPrompt}
            onSteerPromptChange={setSteerPrompt}
            onSteerSubmit={handleSteerSubmit}
            onAutoCorrect={handleAutoCorrect}
            apiUrl={API_URL}
            compareMode={compareMode}
            setCompareMode={setCompareMode}
            naiveResponse={naiveResponse}
            naiveDocuments={naiveDocuments}
            naiveGraderResults={naiveGraderResults}
            soundEnabled={soundEnabled}
            setSoundEnabled={setSoundEnabled}
          />
        </section>

        {/* Right pane - LangGraph Visualization Canvas & Knowledge Graph */}
        <section style={{ height: "100%", overflow: "hidden", display: "flex", flexDirection: "column" }}>
          {/* Tab Selector */}
          <div style={{ display: "flex", padding: "8px 16px", gap: "8px", borderBottom: "1px solid var(--border-color)", backgroundColor: "var(--bg-card)" }}>
            <button 
              onClick={() => setActiveRightTab("execution")}
              style={{
                background: activeRightTab === "execution" ? "rgba(0, 242, 254, 0.1)" : "transparent",
                color: activeRightTab === "execution" ? "var(--color-primary)" : "var(--text-muted)",
                border: "1px solid",
                borderColor: activeRightTab === "execution" ? "var(--color-primary)" : "transparent",
                padding: "6px 12px",
                borderRadius: "6px",
                fontSize: "12px",
                fontWeight: 600,
                cursor: "pointer",
                transition: "all 0.2s"
              }}
            >
              LangGraph Execution Trace
            </button>
            <button 
              onClick={() => setActiveRightTab("knowledge")}
              style={{
                background: activeRightTab === "knowledge" ? "rgba(0, 242, 254, 0.1)" : "transparent",
                color: activeRightTab === "knowledge" ? "var(--color-primary)" : "var(--text-muted)",
                border: "1px solid",
                borderColor: activeRightTab === "knowledge" ? "var(--color-primary)" : "transparent",
                padding: "6px 12px",
                borderRadius: "6px",
                fontSize: "12px",
                fontWeight: 600,
                cursor: "pointer",
                transition: "all 0.2s"
              }}
            >
              Semantic Knowledge Graph
            </button>
          </div>

          <div style={{ flexGrow: 1, position: "relative" }}>
            {activeRightTab === "execution" ? (
              <VisualGraph 
                activeNode={activeNode}
                steps={currentSteps}
                graderResults={currentGraderResults}
                documents={documents}
                retrievedChunks={retrievedChunks}
                onNodeClick={handleRewindNodeClick}
              />
            ) : (
              <KnowledgeGraphViewer apiUrl={API_URL} />
            )}
          </div>
        </section>
      </main>

      {/* State Rewind Modal */}
      {isRewindModalOpen && rewindNode && (
        <div className="rewind-backdrop" onClick={() => setIsRewindModalOpen(false)}>
          <form className="rewind-modal" onClick={(e) => e.stopPropagation()} onSubmit={handleRewindSubmit}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", borderBottom: "1px solid var(--border-color)", paddingBottom: "10px" }}>
              <h3 style={{ margin: 0, fontSize: "14px", color: "var(--color-primary)", fontWeight: "600" }}>
                ⏳ Time-Travel Fork: {rewindNode.toUpperCase().replace("_", " ")}
              </h3>
              <button 
                type="button" 
                onClick={() => setIsRewindModalOpen(false)}
                style={{ background: "none", border: "none", color: "var(--text-muted)", cursor: "pointer", fontSize: "14px" }}
              >
                ✕
              </button>
            </div>
            
            <div style={{ display: "flex", flexDirection: "column", gap: "12px", marginTop: "10px" }}>
              <div>
                <label style={{ display: "block", fontSize: "11px", color: "var(--text-secondary)", marginBottom: "4px" }}>
                  Question/Query:
                </label>
                <input 
                  type="text" 
                  value={rewindQuestion} 
                  onChange={(e) => setRewindQuestion(e.target.value)}
                  style={{ width: "100%", padding: "8px", backgroundColor: "rgba(0,0,0,0.4)", border: "1px solid var(--border-color)", borderRadius: "6px", color: "var(--text-primary)", fontSize: "12px" }}
                />
              </div>

              {rewindNode === "generate" && (
                <div>
                  <label style={{ display: "block", fontSize: "11px", color: "var(--text-secondary)", marginBottom: "4px" }}>
                    Previous Generated Text:
                  </label>
                  <textarea 
                    value={rewindGeneration} 
                    onChange={(e) => setRewindGeneration(e.target.value)}
                    rows={4}
                    style={{ width: "100%", padding: "8px", backgroundColor: "rgba(0,0,0,0.4)", border: "1px solid var(--border-color)", borderRadius: "6px", color: "var(--text-primary)", fontSize: "12px", fontFamily: "var(--font-mono)" }}
                  />
                </div>
              )}

              <div>
                <label style={{ display: "block", fontSize: "11px", color: "var(--text-secondary)", marginBottom: "4px" }}>
                  Inject User Override / Steering:
                </label>
                <textarea 
                  value={rewindUserOverride} 
                  placeholder="Specify corrective suggestions or factual updates to steer the generation node..."
                  onChange={(e) => setRewindUserOverride(e.target.value)}
                  rows={2}
                  style={{ width: "100%", padding: "8px", backgroundColor: "rgba(0,0,0,0.4)", border: "1px solid var(--border-color)", borderRadius: "6px", color: "var(--text-primary)", fontSize: "12px" }}
                />
              </div>
            </div>

            <div style={{ display: "flex", justifyContent: "flex-end", gap: "8px", marginTop: "16px", borderTop: "1px solid var(--border-color)", paddingTop: "12px" }}>
              <button 
                type="button" 
                onClick={() => setIsRewindModalOpen(false)}
                style={{ padding: "8px 12px", background: "none", border: "1px solid var(--border-color)", color: "var(--text-primary)", borderRadius: "6px", fontSize: "12px", cursor: "pointer" }}
              >
                Cancel
              </button>
              <button 
                type="submit"
                className="send-btn"
                style={{ padding: "8px 16px", fontSize: "12px", borderRadius: "6px" }}
              >
                Fork & Resume
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}

export default App;

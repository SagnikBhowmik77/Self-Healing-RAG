import React, { useState } from "react";
import { Play, Sparkles, CheckCircle2, ShieldAlert, RotateCw } from "lucide-react";

interface GraderResult {
  step: string;
  verdict: string;
  details: string;
}

interface VisualGraphProps {
  activeNode: string | null;
  steps: string[];
  graderResults: GraderResult[];
  documents?: any[];
  retrievedChunks?: any[];
  onNodeClick?: (nodeId: string) => void;
}

export const VisualGraph: React.FC<VisualGraphProps> = ({
  activeNode,
  steps,
  graderResults,
  onNodeClick
}) => {
  // Define layout coordinates for workflow nodes (w=130, h=46)
  const nodes = [
    { id: "retrieve", label: "Retrieve Context", desc: "Query ChromaDB", x: 40, y: 30, glow: "var(--color-primary)" },
    { id: "grade_documents", label: "Grade Documents", desc: "Filter Out Irrelevant", x: 230, y: 30, glow: "var(--color-warning)" },
    { id: "generate", label: "Generate Answer", desc: "Synthesize LLM Response", x: 420, y: 30, glow: "var(--color-purple)" },
    { id: "grade_generation", label: "Critique Grader", desc: "Validate Groundedness", x: 420, y: 125, glow: "var(--color-danger)" },
    { id: "transform_query", label: "Transform Query", desc: "Refine Search Keywords", x: 230, y: 220, glow: "var(--color-warning)" },
    { id: "web_search", label: "Web Search", desc: "Query DuckDuckGo", x: 40, y: 220, glow: "var(--color-primary)" },
    { id: "end", label: "Grounded Answer", desc: "Approved & Citation Safe", x: 420, y: 220, glow: "var(--color-success)" }
  ];

  const nodeWidth = 140;
  const nodeHeight = 50;

  const [isMonologueExpanded, setIsMonologueExpanded] = useState(true);

  // Check if an edge is currently active
  const isEdgeActive = (source: string, target: string) => {
    if (!activeNode && steps.length === 0) return false;
    
    const lastNode = steps[steps.length - 2];
    const currentNode = steps[steps.length - 1];
    
    if (source === "retrieve" && target === "grade_documents") {
      return currentNode === "grade_documents" || (lastNode === "retrieve" && currentNode === "grade_documents");
    }
    if (source === "grade_documents" && target === "generate") {
      return currentNode === "generate" && lastNode === "grade_documents";
    }
    if (source === "grade_documents" && target === "transform_query") {
      return currentNode === "transform_query" && lastNode === "grade_documents";
    }
    if (source === "transform_query" && target === "web_search") {
      return currentNode === "web_search" || (lastNode === "transform_query" && currentNode === "web_search");
    }
    if (source === "web_search" && target === "retrieve") {
      return currentNode === "retrieve" && steps.includes("web_search");
    }
    if (source === "generate" && target === "grade_generation") {
      return currentNode === "grade_generation" || (lastNode === "generate" && currentNode === "grade_generation");
    }
    if (source === "grade_generation" && target === "generate") {
      return (activeNode === "generate" && graderResults.some(r => r.step === "grade_hallucination" && r.verdict.toLowerCase().includes("no"))) || (currentNode === "generate" && lastNode === "grade_generation");
    }
    if (source === "grade_generation" && target === "transform_query") {
      return (currentNode === "transform_query" && lastNode === "grade_generation") || (activeNode === "transform_query" && lastNode === "grade_generation");
    }
    if (source === "grade_generation" && target === "end") {
      return steps.includes("end") || (currentNode === "end" && lastNode === "grade_generation");
    }
    
    return false;
  };

  const getNodeStatusClass = (nodeId: string) => {
    if (activeNode === nodeId) {
      if (nodeId === "generate" && graderResults.some(r => r.step === "grade_hallucination" && r.verdict.toLowerCase().includes("no"))) {
        return "active error-state"; // Hallucinating
      }
      return "active";
    }
    
    if (steps.includes(nodeId)) {
      if (nodeId === "grade_documents" && graderResults.some(r => r.step === "grade_documents" && r.verdict.toLowerCase().includes("no relevance"))) {
        return "completed warning-state";
      }
      if (nodeId === "grade_generation" && graderResults.some(r => r.verdict.toLowerCase().includes("no"))) {
        return "completed error-state";
      }
      return "completed";
    }
    
    return "idle";
  };

  return (
    <div className="graph-container glass-panel" style={{ display: "flex", flexDirection: "column", height: "100%", overflowY: "auto" }}>
      <div className="section-title">
        <Sparkles size={14} className="upload-zone-icon" />
        LangGraph Cycles Visualizer
      </div>

      <div className="visual-canvas" style={{ minHeight: "280px", height: "280px", flexShrink: 0 }}>
        {/* Dynamic Glow Bubble that floats behind active node */}
        {activeNode && (() => {
          const node = nodes.find(n => n.id === activeNode);
          if (node) {
            return (
              <div 
                className="glow-bubble" 
                style={{
                  left: `${node.x + nodeWidth/2 - 75}px`,
                  top: `${node.y + nodeHeight/2 - 75}px`,
                  "--color-primary-rgb": node.id === "generate" ? "192, 132, 252" : node.id === "end" ? "0, 255, 135" : "0, 242, 254"
                } as React.CSSProperties}
              />
            );
          }
          return null;
        })()}

        <svg className="svg-canvas" viewBox="0 0 600 300">
          <defs>
            <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="rgba(255,255,255,0.2)" />
            </marker>
            <marker id="arrow-active" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--color-primary)" />
            </marker>
            <marker id="arrow-success" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--color-success)" />
            </marker>
          </defs>

          {/* ── EDGES / PATHS ──────────────────────────────────────────────── */}
          
          {/* Retrieve -> Grade Docs */}
          <line 
            x1={40 + nodeWidth} y1={30 + nodeHeight/2} 
            x2={230} y2={30 + nodeHeight/2} 
            className={`edge-path ${isEdgeActive("retrieve", "grade_documents") ? "active" : ""}`}
            markerEnd={isEdgeActive("retrieve", "grade_documents") ? "url(#arrow-active)" : "url(#arrow)"}
          />

          {/* Grade Docs -> Generate */}
          <line 
            x1={230 + nodeWidth} y1={30 + nodeHeight/2} 
            x2={420} y2={30 + nodeHeight/2} 
            className={`edge-path ${isEdgeActive("grade_documents", "generate") ? "active" : ""}`}
            markerEnd={isEdgeActive("grade_documents", "generate") ? "url(#arrow-active)" : "url(#arrow)"}
          />

          {/* Grade Docs -> Transform Query */}
          <line 
            x1={230 + nodeWidth/2} y1={30 + nodeHeight} 
            x2={230 + nodeWidth/2} y2={220} 
            className={`edge-path ${isEdgeActive("grade_documents", "transform_query") ? "active" : ""}`}
            markerEnd={isEdgeActive("grade_documents", "transform_query") ? "url(#arrow-active)" : "url(#arrow)"}
          />

          {/* Transform Query -> Web Search */}
          <line 
            x1={230} y1={220 + nodeHeight/2} 
            x2={40 + nodeWidth} y2={220 + nodeHeight/2} 
            className={`edge-path ${isEdgeActive("transform_query", "web_search") ? "active" : ""}`}
            markerEnd={isEdgeActive("transform_query", "web_search") ? "url(#arrow-active)" : "url(#arrow)"}
          />

          {/* Web Search -> Retrieve */}
          <line 
            x1={40 + nodeWidth/2} y1={220} 
            x2={40 + nodeWidth/2} y2={30 + nodeHeight} 
            className={`edge-path ${isEdgeActive("web_search", "retrieve") ? "active" : ""}`}
            markerEnd={isEdgeActive("web_search", "retrieve") ? "url(#arrow-active)" : "url(#arrow)"}
          />

          {/* Generate -> Grade Generation */}
          <line 
            x1={420 + nodeWidth/2} y1={30 + nodeHeight} 
            x2={420 + nodeWidth/2} y2={125} 
            className={`edge-path ${isEdgeActive("generate", "grade_generation") ? "active" : ""}`}
            markerEnd={isEdgeActive("generate", "grade_generation") ? "url(#arrow-active)" : "url(#arrow)"}
          />

          {/* Grade Generation -> End */}
          <line 
            x1={420 + nodeWidth/2} y1={125 + nodeHeight} 
            x2={420 + nodeWidth/2} y2={220} 
            className={`edge-path ${isEdgeActive("grade_generation", "end") ? "active success-route" : ""}`}
            markerEnd={isEdgeActive("grade_generation", "end") ? "url(#arrow-success)" : "url(#arrow)"}
          />

          {/* Grade Generation -> Transform Query (Not Useful route) */}
          <path 
            d={`M ${420} ${125 + nodeHeight/2} Q ${325} ${170} ${230 + nodeWidth} ${220 + nodeHeight/2}`} 
            fill="none" 
            className={`edge-path ${isEdgeActive("grade_generation", "transform_query") ? "active" : ""}`}
            markerEnd={isEdgeActive("grade_generation", "transform_query") ? "url(#arrow-active)" : "url(#arrow)"}
          />

          {/* Grade Generation -> Generate (Hallucination Loop) */}
          <path 
            d={`M ${420} ${125 + 10} Q ${370} ${95} ${420} ${30 + nodeHeight - 10}`} 
            fill="none" 
            className={`edge-path ${isEdgeActive("grade_generation", "generate") ? "active" : ""}`}
            markerEnd={isEdgeActive("grade_generation", "generate") ? "url(#arrow-active)" : "url(#arrow)"}
          />

          {/* ── NODES ──────────────────────────────────────────────────────── */}
          {nodes.map((node) => {
            const statusClass = getNodeStatusClass(node.id);
            return (
              <g 
                key={node.id} 
                className={`node-group ${statusClass}`}
                transform={`translate(${node.x}, ${node.y})`}
                style={{ "--glow-color": node.glow, cursor: node.id !== "end" ? "pointer" : "default" } as React.CSSProperties}
                onClick={() => {
                  if (node.id !== "end") {
                    onNodeClick?.(node.id);
                  }
                }}
              >
                <rect 
                  width={nodeWidth} 
                  height={nodeHeight} 
                  className="node-rect"
                />
                
                {/* Node Title */}
                <text 
                  x={nodeWidth/2} 
                  y={20} 
                  className="node-text"
                >
                  {node.label}
                </text>
                
                {/* Node Subtitle */}
                <text 
                  x={nodeWidth/2} 
                  y={35} 
                  className="node-desc"
                >
                  {node.desc}
                </text>
                
                {node.id !== "end" && (
                  <title>Click to inspect state or fork pipeline from this node</title>
                )}
              </g>
            );
          })}
        </svg>
      </div>

      {/* Critic's Monologue Accordion */}
      {graderResults.some(r => r.step.includes("hallucination") || r.verdict.toLowerCase().includes("no")) && (
        <div className="monologue-accordion" style={{
          border: "1px solid var(--border-color)",
          borderRadius: "12px",
          backgroundColor: "rgba(192, 132, 252, 0.05)",
          overflow: "hidden",
          flexShrink: 0
        }}>
          <div 
            onClick={() => setIsMonologueExpanded(!isMonologueExpanded)}
            style={{
              padding: "12px 16px",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              cursor: "pointer",
              userSelect: "none",
              backgroundColor: "rgba(192, 132, 252, 0.08)",
              borderBottom: isMonologueExpanded ? "1px solid var(--border-color)" : "none"
            }}
          >
            <h5 style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "12px", color: "var(--color-purple)", fontWeight: "600", margin: 0 }}>
              <Sparkles size={12} />
              Critic's Healing Monologue
            </h5>
            <span style={{ fontSize: "10px", color: "var(--color-purple)" }}>
              {isMonologueExpanded ? "Collapse" : "Expand"}
            </span>
          </div>
          
          {isMonologueExpanded && (
            <div style={{ padding: "16px", display: "flex", flexDirection: "column", gap: "10px", maxHeight: "150px", overflowY: "auto" }}>
              {graderResults.filter(r => r.verdict.toLowerCase().includes("no") || r.step.includes("hallucination")).map((res, idx) => (
                <div key={idx} style={{
                  fontSize: "12px",
                  lineHeight: "1.5",
                  color: "var(--text-secondary)",
                  padding: "10px",
                  borderRadius: "8px",
                  backgroundColor: "rgba(0, 0, 0, 0.2)",
                  borderLeft: "3px solid var(--color-danger)"
                }}>
                  <div style={{ fontWeight: "600", color: "var(--text-primary)", marginBottom: "4px" }}>
                    Critique Feedback Loop #{idx + 1} ({res.step === "grade_hallucination" ? "Hallucination" : "Usefulness"}):
                  </div>
                  <p style={{ fontStyle: "italic", color: "var(--color-danger)" }}>"{res.details}"</p>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Grader Verdict Logs */}
      <div className="grader-overlay" style={{ flexGrow: 1 }}>
        <h4 style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "12px", color: "var(--text-secondary)" }}>
          <Play size={12} fill="var(--color-primary)" stroke="none" />
          Critic Agent Audit Feed
        </h4>
        
        {graderResults.length === 0 ? (
          <p style={{ color: "var(--text-muted)", fontSize: "11px", fontStyle: "italic" }}>
            Start a chat query to view real-time grading reports...
          </p>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
            {graderResults.map((result, idx) => {
              let statusColor = "var(--text-muted)";
              let Icon = RotateCw;
              
              if (result.verdict.toLowerCase().includes("yes") || result.verdict.toLowerCase().includes("relevant")) {
                statusColor = "var(--color-success)";
                Icon = CheckCircle2;
              } else if (result.verdict.toLowerCase().includes("no")) {
                statusColor = "var(--color-danger)";
                Icon = ShieldAlert;
              } else if (result.verdict.toLowerCase().includes("relevance")) {
                statusColor = "var(--color-warning)";
                Icon = ShieldAlert;
              }

              return (
                <div 
                  key={idx} 
                  className="grader-card" 
                  style={{ "--status-color": statusColor } as React.CSSProperties}
                >
                  <div className="grader-verdict" style={{ color: statusColor }}>
                    <span>{result.step.toUpperCase().replace("_", " ")}</span>
                    <span style={{ display: "flex", alignItems: "center", gap: "4px", fontSize: "11px" }}>
                      <Icon size={12} />
                      {result.verdict}
                    </span>
                  </div>
                  <div className="grader-details">{result.details}</div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};

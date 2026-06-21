import React, { useState, useEffect, useRef, useCallback } from "react";
import ForceGraph2D from "react-force-graph-2d";
import { Maximize2, Minimize2, ZoomIn, ZoomOut, Database } from "lucide-react";

interface KnowledgeGraphProps {
  apiUrl: string;
}

export const KnowledgeGraphViewer: React.FC<KnowledgeGraphProps> = ({ apiUrl }) => {
  const [graphData, setGraphData] = useState({ nodes: [], links: [] });
  const [isLoading, setIsLoading] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [isReanalyzing, setIsReanalyzing] = useState(false);
  const [reanalyzeMsg, setReanalyzeMsg] = useState<string | null>(null);
  const fgRef = useRef<any>(null);

  const fetchGraphData = useCallback(async () => {
    setIsLoading(true);
    try {
      const res = await fetch(`${apiUrl}/graph/knowledge`);
      if (res.ok) {
        const data = await res.json();
        setGraphData(data);
      }
    } catch (e) {
      console.error("Failed to fetch knowledge graph data", e);
    } finally {
      setIsLoading(false);
    }
  }, [apiUrl]);

  useEffect(() => {
    fetchGraphData();
  }, [fetchGraphData]);

  // Handle graph centering
  useEffect(() => {
    if (graphData.nodes.length > 0 && fgRef.current) {
      setTimeout(() => {
        fgRef.current.zoomToFit(400, 50);
      }, 500);
    }
  }, [graphData]);

  const reanalyzeAll = useCallback(async () => {
    setIsReanalyzing(true);
    setReanalyzeMsg(null);
    try {
      const res = await fetch(`${apiUrl}/documents/reanalyze-all`, { method: "POST" });
      if (res.ok) {
        const data = await res.json();
        setReanalyzeMsg(`✅ ${data.message}`);
        // Poll for results after a delay
        setTimeout(() => {
          fetchGraphData();
          setReanalyzeMsg(null);
        }, 20000);
      } else {
        setReanalyzeMsg("❌ Failed to trigger re-analysis.");
      }
    } catch (e) {
      setReanalyzeMsg("❌ Error connecting to backend.");
    } finally {
      setIsReanalyzing(false);
    }
  }, [apiUrl, fetchGraphData]);

  const toggleFullscreen = () => {
    setIsFullscreen(!isFullscreen);
  };

  return (
    <div 
      className={`knowledge-graph-container ${isFullscreen ? "fullscreen-mode" : ""}`}
      style={{
        width: "100%",
        height: isFullscreen ? "100vh" : "100%",
        position: isFullscreen ? "fixed" : "relative",
        top: isFullscreen ? 0 : "auto",
        left: isFullscreen ? 0 : "auto",
        zIndex: isFullscreen ? 1000 : 1,
        backgroundColor: "var(--bg-card)",
        border: isFullscreen ? "none" : "1px solid var(--border-color)",
        borderRadius: isFullscreen ? 0 : "12px",
        overflow: "hidden",
        display: "flex",
        flexDirection: "column"
      }}
    >
      <div 
        style={{ 
          display: "flex", 
          justifyContent: "space-between", 
          alignItems: "center", 
          padding: "12px 16px",
          borderBottom: "1px solid var(--border-color)",
          background: "rgba(0, 0, 0, 0.2)"
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "8px", color: "var(--color-primary)", fontWeight: "600", fontSize: "14px" }}>
          <Database size={16} />
          <span>Semantic Knowledge Graph</span>
          <span style={{ fontSize: "11px", color: "var(--text-muted)", marginLeft: "8px", fontWeight: "normal" }}>
            {graphData.nodes.length} entities • {graphData.links.length} relations
          </span>
        </div>
        
        <div style={{ display: "flex", gap: "8px" }}>
          <button onClick={fetchGraphData} style={btnStyle} title="Refresh Graph">
            ↻ Refresh
          </button>
          <button 
            onClick={reanalyzeAll} 
            disabled={isReanalyzing}
            style={{ ...btnStyle, color: isReanalyzing ? "var(--text-muted)" : "var(--color-success)", borderColor: isReanalyzing ? "var(--border-color)" : "rgba(0,255,135,0.3)" }} 
            title="Extract Knowledge Graph from all indexed documents"
          >
            {isReanalyzing ? "⏳ Analyzing..." : "⚡ Re-Analyze All Docs"}
          </button>
          <button onClick={() => fgRef.current?.zoom(fgRef.current.zoom() * 1.2, 400)} style={btnStyle} title="Zoom In">
            <ZoomIn size={14} />
          </button>
          <button onClick={() => fgRef.current?.zoom(fgRef.current.zoom() / 1.2, 400)} style={btnStyle} title="Zoom Out">
            <ZoomOut size={14} />
          </button>
          <button onClick={toggleFullscreen} style={btnStyle} title="Toggle Fullscreen">
            {isFullscreen ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
          </button>
        </div>
      </div>

      <div style={{ flexGrow: 1, position: "relative", display: "flex", flexDirection: "column" }}>
        {reanalyzeMsg && (
          <div style={{ padding: "10px 16px", fontSize: "11px", backgroundColor: "rgba(0, 242, 254, 0.08)", borderBottom: "1px solid rgba(0, 242, 254, 0.2)", color: "var(--color-primary)" }}>
            {reanalyzeMsg}
          </div>
        )}
        <div style={{ flexGrow: 1, position: "relative" }}>
        {isLoading ? (
          <div style={{ position: "absolute", top: "50%", left: "50%", transform: "translate(-50%, -50%)", color: "var(--color-primary)", display: "flex", flexDirection: "column", alignItems: "center", gap: "10px" }}>
            <div className="status-dot loading" style={{ margin: 0 }} />
            <span style={{ fontSize: "12px" }}>Extracting Semantic Network...</span>
          </div>
        ) : graphData.nodes.length === 0 ? (
          <div style={{ position: "absolute", top: "50%", left: "50%", transform: "translate(-50%, -50%)", color: "var(--text-muted)", textAlign: "center", fontSize: "13px" }}>
            <Database size={32} style={{ opacity: 0.3, margin: "0 auto 10px auto" }} />
            <p style={{ margin: "0 0 8px 0" }}>No knowledge graph data yet.</p>
            <span style={{ fontSize: "11px", display: "block", marginBottom: "14px" }}>If you already have documents indexed, click ⚡ Re-Analyze All Docs above.</span>
            <button
              onClick={reanalyzeAll}
              disabled={isReanalyzing}
              style={{ backgroundColor: "rgba(0,255,135,0.1)", border: "1px solid rgba(0,255,135,0.4)", color: "var(--color-success)", padding: "8px 16px", borderRadius: "8px", cursor: "pointer", fontSize: "12px" }}
            >
              {isReanalyzing ? "⏳ Analyzing... (this may take ~30s per doc)" : "⚡ Re-Analyze All Docs Now"}
            </button>
          </div>
        ) : (
          <ForceGraph2D
            ref={fgRef}
            graphData={graphData}
            width={isFullscreen ? window.innerWidth : undefined}
            height={isFullscreen ? window.innerHeight - 50 : undefined}
            backgroundColor="transparent"
            
            nodeLabel="id"
            nodeColor={(node: any) => {
              // Color nodes by group type
              const type = (node.group || "").toLowerCase();
              if (type.includes("person")) return "#ff6b6b";
              if (type.includes("org")) return "#4dabf7";
              if (type.includes("tech") || type.includes("concept")) return "#20c997";
              return "#ffd43b";
            }}
            nodeRelSize={6}
            
            linkColor={() => "rgba(255, 255, 255, 0.15)"}
            linkWidth={1.5}
            linkDirectionalArrowLength={3.5}
            linkDirectionalArrowRelPos={1}
            linkLabel={(link: any) => `<span style="background: rgba(0,0,0,0.8); padding: 2px 4px; border-radius: 4px; font-size: 10px; color: #fff;">${link.label}</span>`}
            
            onNodeClick={(node) => {
              // Center/zoom on node
              fgRef.current?.centerAt(node.x, node.y, 1000);
              fgRef.current?.zoom(4, 2000);
            }}
          />
        )}
        </div>
      </div>
    </div>
  );
};

const btnStyle = {
  background: "rgba(255, 255, 255, 0.05)",
  border: "1px solid var(--border-color)",
  color: "var(--text-secondary)",
  padding: "4px 8px",
  borderRadius: "6px",
  cursor: "pointer",
  display: "flex",
  alignItems: "center",
  justifyContent: "center",
  transition: "all 0.2s"
};

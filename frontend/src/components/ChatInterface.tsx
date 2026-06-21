import React, { useState, useRef, useEffect } from "react";
import { Send, Terminal, ChevronDown, ChevronUp, Bot, User, HelpCircle, Volume2, VolumeX, Split, Download, Sparkles } from "lucide-react";
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip as RechartsTooltip, CartesianGrid, LineChart, Line, PieChart, Pie, Cell } from "recharts";

interface GraderResult {
  step: string;
  verdict: string;
  details: string;
}

export interface Message {
  id: string;
  sender: "user" | "assistant";
  text: string;
  steps: string[];
  graderResults: GraderResult[];
  promptTokens?: number;
  completionTokens?: number;
  totalCost?: number;
  latency?: number;
  naiveText?: string;
  naiveDocuments?: any[];
  naiveGraderResults?: any[];
}

interface ChatInterfaceProps {
  messages: Message[];
  onSendMessage: (text: string) => void;
  isLoading: boolean;
  activeNode: string | null;
  onSelectMessage: (msg: Message) => void;
  onCitationHover?: (source: string | null) => void;
  isPaused: boolean;
  currentCritique: string;
  steerPrompt: string;
  onSteerPromptChange: (val: string) => void;
  onSteerSubmit: (e: React.FormEvent) => void;
  onAutoCorrect: () => void;
  apiUrl: string;
  compareMode: boolean;
  setCompareMode: (val: boolean) => void;
  naiveResponse: string;
  naiveDocuments: any[];
  naiveGraderResults: any[];
  soundEnabled: boolean;
  setSoundEnabled: (val: boolean) => void;
}

// Client-side Web Audio Synthesizer for high-fidelity sci-fi telemetry sounds
class WebAudioSynth {
  private ctx: AudioContext | null = null;
  private humOsc: OscillatorNode | null = null;
  private humGain: GainNode | null = null;
  private isMuted: boolean = true;

  setMuted(muted: boolean) {
    this.isMuted = muted;
    if (muted) {
      this.stopHum();
    }
  }

  private init() {
    if (!this.ctx) {
      this.ctx = new (window.AudioContext || (window as any).webkitAudioContext)();
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume();
    }
  }

  playClick() {
    if (this.isMuted) return;
    try {
      this.init();
      if (!this.ctx) return;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      
      osc.type = "sine";
      osc.frequency.setValueAtTime(1000, this.ctx.currentTime);
      osc.frequency.exponentialRampToValueAtTime(300, this.ctx.currentTime + 0.05);
      
      gain.gain.setValueAtTime(0.04, this.ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.0001, this.ctx.currentTime + 0.05);
      
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      
      osc.start();
      osc.stop(this.ctx.currentTime + 0.05);
    } catch (e) {
      console.error("Audio error:", e);
    }
  }

  startHum() {
    if (this.isMuted) return;
    try {
      this.init();
      if (!this.ctx || this.humOsc) return;
      this.humOsc = this.ctx.createOscillator();
      this.humGain = this.ctx.createGain();
      
      this.humOsc.type = "sawtooth";
      this.humOsc.frequency.setValueAtTime(65, this.ctx.currentTime); // Low Hum
      
      const filter = this.ctx.createBiquadFilter();
      filter.type = "lowpass";
      filter.frequency.setValueAtTime(110, this.ctx.currentTime);
      
      this.humGain.gain.setValueAtTime(0.02, this.ctx.currentTime);
      
      this.humOsc.connect(filter);
      filter.connect(this.humGain);
      this.humGain.connect(this.ctx.destination);
      
      this.humOsc.start();
    } catch (e) {
      console.error("Audio error:", e);
    }
  }

  stopHum() {
    try {
      if (this.humOsc) {
        this.humOsc.stop();
        this.humOsc.disconnect();
        this.humOsc = null;
      }
      if (this.humGain) {
        this.humGain.disconnect();
        this.humGain = null;
      }
    } catch (e) {
      console.error("Audio error:", e);
    }
  }

  playSuccess() {
    if (this.isMuted) return;
    try {
      this.init();
      if (!this.ctx) return;
      const now = this.ctx.currentTime;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      
      osc.type = "triangle";
      osc.frequency.setValueAtTime(523.25, now); // C5
      osc.frequency.setValueAtTime(659.25, now + 0.07); // E5
      osc.frequency.setValueAtTime(783.99, now + 0.14); // G5
      osc.frequency.setValueAtTime(1046.50, now + 0.21); // C6
      
      gain.gain.setValueAtTime(0.07, now);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.4);
      
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      
      osc.start();
      osc.stop(now + 0.4);
    } catch (e) {
      console.error("Audio error:", e);
    }
  }

  playWarning() {
    if (this.isMuted) return;
    try {
      this.init();
      if (!this.ctx) return;
      const now = this.ctx.currentTime;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      
      osc.type = "sawtooth";
      osc.frequency.setValueAtTime(130, now);
      osc.frequency.setValueAtTime(100, now + 0.12);
      
      gain.gain.setValueAtTime(0.06, now);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.25);
      
      const filter = this.ctx.createBiquadFilter();
      filter.type = "lowpass";
      filter.frequency.setValueAtTime(180, now);
      
      osc.connect(filter);
      filter.connect(gain);
      gain.connect(this.ctx.destination);
      
      osc.start();
      osc.stop(now + 0.25);
    } catch (e) {
      console.error("Audio error:", e);
    }
  }
}

// Matrix-style character streaming subtitles component
const ThoughtTicker: React.FC<{ text: string }> = ({ text }) => {
  const [displayedText, setDisplayedText] = useState("");

  useEffect(() => {
    let index = 0;
    setDisplayedText("");
    if (!text) return;

    const timer = setInterval(() => {
      setDisplayedText((prev) => prev + text.charAt(index));
      index++;
      if (index >= text.length) {
        clearInterval(timer);
      }
    }, 18);

    return () => clearInterval(timer);
  }, [text]);

  return (
    <div className="subtitle-terminal">
      <span style={{ color: "var(--color-primary)", fontWeight: 700 }}>SYS_AUDIT_LOG &gt;</span>
      <span style={{ marginLeft: "6px" }}>{displayedText}</span>
      <span className="subtitle-cursor" />
    </div>
  );
};

export const ChatInterface: React.FC<ChatInterfaceProps> = ({
  messages,
  onSendMessage,
  isLoading,
  activeNode,
  onSelectMessage,
  onCitationHover,
  isPaused,
  currentCritique,
  steerPrompt,
  onSteerPromptChange,
  onSteerSubmit,
  onAutoCorrect,
  apiUrl,
  compareMode,
  setCompareMode,
  naiveResponse,
  naiveDocuments: _naiveDocuments,
  naiveGraderResults: _naiveGraderResults,
  soundEnabled,
  setSoundEnabled
}) => {
  const [input, setInput] = useState("");
  const [expandedTraceId, setExpandedTraceId] = useState<string | null>(null);
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const synth = useRef(new WebAudioSynth());

  // Watch sound triggers
  useEffect(() => {
    synth.current.setMuted(!soundEnabled);
  }, [soundEnabled]);

  useEffect(() => {
    if (!soundEnabled) return;
    
    if (isLoading && activeNode) {
      synth.current.playClick();
      if (activeNode === "retrieve") {
        synth.current.startHum();
      }
    } else if (isPaused) {
      synth.current.stopHum();
      synth.current.playWarning();
    } else if (!isLoading && !activeNode) {
      synth.current.stopHum();
      if (messages.length > 0) {
        synth.current.playSuccess();
      }
    }
  }, [activeNode, isLoading, isPaused, soundEnabled, messages.length]);

  // Autocomplete Suggestions pre-fetching
  useEffect(() => {
    if (!input.trim() || input.trim().length < 3 || isLoading || isPaused) {
      setSuggestions([]);
      return;
    }

    const delayTimer = setTimeout(async () => {
      try {
        const response = await fetch(`${apiUrl}/documents/suggest?query=${encodeURIComponent(input)}`);
        if (response.ok) {
          const data = await response.json();
          setSuggestions(data);
        }
      } catch (err) {
        console.error("Suggestions error:", err);
      }
    }, 250);

    return () => clearTimeout(delayTimer);
  }, [input, apiUrl, isLoading, isPaused]);

  const renderMessageText = (text?: string) => {
    if (!text) return "";
    
    // Split text by markdown chart blocks
    const chartRegex = /```chart\n([\s\S]*?)\n```/g;
    const blocks = [];
    let lastIndex = 0;
    
    let match;
    while ((match = chartRegex.exec(text)) !== null) {
      if (match.index > lastIndex) {
        blocks.push({ type: "text", content: text.substring(lastIndex, match.index) });
      }
      try {
        const chartData = JSON.parse(match[1]);
        blocks.push({ type: "chart", content: chartData });
      } catch (e) {
        blocks.push({ type: "text", content: `[Invalid Chart JSON: ${e}]` });
      }
      lastIndex = match.index + match[0].length;
    }
    
    if (lastIndex < text.length) {
      blocks.push({ type: "text", content: text.substring(lastIndex) });
    }

    const COLORS = ['#00f2fe', '#4facfe', '#4dabf7', '#ff6b6b', '#20c997'];

    return blocks.map((block, index) => {
      if (block.type === "chart") {
        const { type, title, xKey, yKey, data } = block.content;
        return (
          <div key={index} style={{ width: '100%', height: 300, margin: '20px 0', backgroundColor: 'rgba(255,255,255,0.02)', padding: '15px', borderRadius: '8px', border: '1px solid var(--border-color)' }}>
            <h4 style={{ textAlign: 'center', marginBottom: '15px', color: 'var(--text-secondary)' }}>{title}</h4>
            <ResponsiveContainer width="100%" height="100%">
              {type === "bar" ? (
                <BarChart data={data}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
                  <XAxis dataKey={xKey} stroke="var(--text-muted)" />
                  <YAxis stroke="var(--text-muted)" />
                  <RechartsTooltip contentStyle={{ backgroundColor: 'var(--bg-panel)', borderColor: 'var(--border-color)' }} />
                  <Bar dataKey={yKey} fill="var(--color-primary)" radius={[4, 4, 0, 0]} />
                </BarChart>
              ) : type === "line" ? (
                <LineChart data={data}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
                  <XAxis dataKey={xKey} stroke="var(--text-muted)" />
                  <YAxis stroke="var(--text-muted)" />
                  <RechartsTooltip contentStyle={{ backgroundColor: 'var(--bg-panel)', borderColor: 'var(--border-color)' }} />
                  <Line type="monotone" dataKey={yKey} stroke="var(--color-primary)" strokeWidth={2} dot={{ r: 4 }} />
                </LineChart>
              ) : type === "pie" ? (
                <PieChart>
                  <Pie data={data} dataKey={yKey} nameKey={xKey} cx="50%" cy="50%" outerRadius={80} fill="var(--color-primary)" label>
                    {data.map((_entry: any, i: number) => (
                      <Cell key={`cell-${i}`} fill={COLORS[i % COLORS.length]} />
                    ))}
                  </Pie>
                  <RechartsTooltip contentStyle={{ backgroundColor: 'var(--bg-panel)', borderColor: 'var(--border-color)' }} />
                </PieChart>
              ) : (
                <div style={{ color: 'var(--color-danger)' }}>Unsupported chart type</div>
              )}
            </ResponsiveContainer>
          </div>
        );
      }
      
      const textContent = block.content as string;
      const citationRegex = /(\[[^\]\s]+\])/g;
      const parts = textContent.split(citationRegex);
      
      return (
        <React.Fragment key={index}>
          {parts.map((part, i) => {
            if (citationRegex.test(part)) {
              const citationText = part.slice(1, -1);
              let sourceName = citationText;
              if (citationText.startsWith("Web: ")) {
                sourceName = citationText.substring(5);
              }
              return (
                <span
                  key={i}
                  className="citation-highlight"
                  onMouseEnter={() => onCitationHover?.(sourceName)}
                  onMouseLeave={() => onCitationHover?.(null)}
                >
                  {part}
                </span>
              );
            }
            // Add basic markdown formatting for bold and linebreaks
            let formattedPart = part;
            return <span key={i} style={{ whiteSpace: 'pre-wrap' }}>{formattedPart}</span>;
          })}
        </React.Fragment>
      );
    });
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isLoading || isPaused) return;
    onSendMessage(input.trim());
    setInput("");
    setSuggestions([]);
  };

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  const toggleTrace = (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    setExpandedTraceId(expandedTraceId === id ? null : id);
  };

  // Get active terminal log thought string
  const getThoughtString = () => {
    if (isPaused && currentCritique) {
      return `HEALING CRITIQUE DETECTED // Grader flagged answer. Instruction: "${currentCritique}"`;
    }
    if (isLoading && activeNode) {
      switch (activeNode) {
        case "retrieve":
          return "CRITICAL ROUTING // Executing parallel Hybrid RRF search on Chroma vector store...";
        case "grade_documents":
          return "DOCUMENT GRADER // Inspecting relevance weights. Pruning irrelevant chunks...";
        case "generate":
          return "LLM GENERATOR // Synthesizing response context parameters using Llama3.1-8B...";
        case "grade_generation":
          return "HALUCINATION AUDITOR // Checking generation output against context boundaries...";
        case "transform_query":
          return "QUERY EXPANDER // Expanding query semantics. Creating fresh search coordinates...";
        case "web_search":
          return "WEB INDEX SCRAPER // Executing DuckDuckGo fallback query mapping...";
        default:
          return `EXECUTION CYCLE // Node completed: ${activeNode.toUpperCase()}...`;
      }
    }
    return "TERMINAL STANDBY // Telemetry calibrated. Awaiting query inputs...";
  };

  const getLoaderText = () => {
    if (!activeNode) return "Agent thinking...";
    switch (activeNode) {
      case "retrieve":
        return "Querying Chroma Vector database...";
      case "grade_documents":
        return "Critic grading document relevance...";
      case "generate":
        return "Synthesizing answers with Llama3...";
      case "grade_generation":
        return "Evaluating generated answer groundedness...";
      case "transform_query":
        return "Reformulating search query term...";
      case "web_search":
        return "Scraping DuckDuckGo search results...";
      default:
        return "Evaluating agent pipeline state...";
    }
  };

  const exportChatTrace = () => {
    if (messages.length === 0) return;
    
    let mdContent = "# Self-Healing RAG Execution Trace\\n\\n";
    mdContent += `*Exported on: ${new Date().toLocaleString()}*\\n\\n---\\n\\n`;
    
    messages.forEach((msg, i) => {
      mdContent += `## Turn ${i + 1}\\n\\n`;
      if (msg.sender === "user") {
        mdContent += `**User:** ${msg.text}\\n\\n`;
      } else {
        mdContent += `### Telemetry\\n`;
        mdContent += `- Latency: ${msg.latency?.toFixed(2) || "0.00"}s\\n`;
        mdContent += `- Tokens: ${msg.promptTokens || 0} prompt / ${msg.completionTokens || 0} completion\\n`;
        mdContent += `- Est. Cost: $${msg.totalCost?.toFixed(6) || "0.000000"}\\n\\n`;
        
        mdContent += `### Execution Steps\\n`;
        mdContent += msg.steps.join(" -> ") + "\\n\\n";
        
        if (msg.graderResults && msg.graderResults.length > 0) {
          mdContent += `### Critic Audits\\n`;
          msg.graderResults.forEach(gr => {
            mdContent += `- **${gr.step}**: ${gr.verdict}\\n`;
            if (gr.details) mdContent += `  - Details: ${gr.details}\\n`;
          });
          mdContent += "\\n";
        }
        
        mdContent += `### Agent Response\\n`;
        mdContent += `${msg.text}\\n\\n---\\n\\n`;
      }
    });

    const blob = new Blob([mdContent], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `RAG_Trace_${Date.now()}.md`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="chat-container">
      <div className="chat-header">
        <div className="chat-header-title">
          <div className={`status-dot ${isLoading ? "loading" : ""}`} />
          <h2>Self-Healing Conversationalist</h2>
        </div>
        
        {/* Controls Toolbar (Split-screen Toggle & Audio Control) */}
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          {/* Export Button */}
          <button
            onClick={exportChatTrace}
            style={{
              background: "rgba(255, 255, 255, 0.02)",
              border: "1px solid var(--border-color)",
              color: "var(--text-secondary)",
              padding: "4px 8px",
              borderRadius: "6px",
              cursor: "pointer",
              display: "flex",
              alignItems: "center",
              gap: "4px",
              fontSize: "11px",
              fontWeight: 600,
              transition: "all var(--transit-fast)"
            }}
            title="Export Execution Trace as Markdown"
          >
            <Download size={12} />
            Export Trace
          </button>
          
          {/* Compare Switch */}
          <button
            onClick={() => setCompareMode(!compareMode)}
            style={{
              background: compareMode ? "rgba(0, 242, 254, 0.12)" : "rgba(255, 255, 255, 0.02)",
              border: "1px solid var(--border-color)",
              color: compareMode ? "var(--color-primary)" : "var(--text-secondary)",
              padding: "4px 8px",
              borderRadius: "6px",
              cursor: "pointer",
              display: "flex",
              alignItems: "center",
              gap: "4px",
              fontSize: "11px",
              fontWeight: 600,
              transition: "all var(--transit-fast)"
            }}
            title="Toggle Split-Screen Compare Arena"
          >
            <Split size={12} />
            Compare
          </button>

          {/* Sound Toggle */}
          <button
            onClick={() => setSoundEnabled(!soundEnabled)}
            style={{
              background: "rgba(255, 255, 255, 0.02)",
              border: "1px solid var(--border-color)",
              color: soundEnabled ? "var(--color-primary)" : "var(--text-muted)",
              padding: "4px",
              borderRadius: "6px",
              cursor: "pointer",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              transition: "all var(--transit-fast)"
            }}
            title={soundEnabled ? "Mute audio synthesis" : "Unmute audio synthesis"}
          >
            {soundEnabled ? <Volume2 size={14} /> : <VolumeX size={14} />}
          </button>
        </div>
      </div>

      <div className="messages-list">
        {messages.length === 0 && (
          <div style={{ display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", height: "100%", gap: "12px", color: "var(--text-secondary)", textAlign: "center", padding: "20px" }}>
            <HelpCircle size={40} strokeWidth={1} style={{ color: "var(--color-primary)" }} />
            <h3 style={{ fontSize: "16px", fontWeight: "600" }}>Ask your vector index anything</h3>
            <p style={{ fontSize: "12px", maxWidth: "280px", color: "var(--text-muted)" }}>
              Upload documents in the sidebar first, or ask general queries to trigger the Web Search fallback cycle.
            </p>
          </div>
        )}

        {messages.map((msg) => {
          if (msg.sender === "user") {
            return (
              <div 
                key={msg.id} 
                className="message-wrapper user"
                style={{ alignSelf: "flex-end" }}
              >
                <div 
                  style={{ 
                    display: "flex", 
                    alignItems: "center", 
                    gap: "6px", 
                    fontSize: "11px", 
                    color: "var(--text-muted)", 
                    marginBottom: "4px",
                    alignSelf: "flex-end"
                  }}
                >
                  You <User size={10} />
                </div>
                <div className="message-bubble">
                  {msg.text}
                </div>
              </div>
            );
          }

          // Assistant message
          if (compareMode) {
            // Render side-by-side Compare Mode for this specific message turn!
            return (
              <div key={msg.id} className="message-wrapper assistant" style={{ alignSelf: "stretch", maxWidth: "100%" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "11px", color: "var(--text-muted)", marginBottom: "4px", paddingLeft: "8px" }}>
                  Self-Healing Agent <Bot size={10} style={{ color: "var(--color-primary)" }} />
                </div>
                
                <div className="chat-arena-split" style={{ marginBottom: "10px" }}>
                  {/* Left Column: Naive RAG */}
                  <div className="compare-pane">
                    <div className="compare-pane-header">
                      <span>Naive RAG (Raw Direct)</span>
                      <span style={{ color: "var(--color-danger)", display: "flex", alignItems: "center", gap: "3px" }}>
                        ⚠️ Unaudited
                      </span>
                    </div>
                    <div style={{ padding: "12px", display: "flex", flexDirection: "column", gap: "10px" }}>
                      <div className="message-bubble" style={{ fontSize: "13px", backgroundColor: "rgba(255, 255, 255, 0.01)", border: "1px solid rgba(255,255,255,0.05)" }}>
                        {renderMessageText(msg.naiveText || msg.text)}
                      </div>

                      {/* Hallucination warning */}
                      {msg.naiveGraderResults?.some(r => r.step === "grade_hallucination" && r.verdict.toLowerCase().includes("no")) && (
                        <div style={{ padding: "8px", borderRadius: "6px", border: "1px solid rgba(255, 88, 88, 0.15)", backgroundColor: "rgba(255, 88, 88, 0.04)", fontSize: "10px" }}>
                          <div style={{ color: "var(--color-danger)", fontWeight: 700, marginBottom: "2px" }}>
                            ⚠️ CRITIC AUDIT FLAGGED HALLUCINATION
                          </div>
                          <div style={{ color: "var(--text-secondary)" }}>
                            Direct generation failed groundedness checks. Answer contains claims not backed by document context.
                          </div>
                        </div>
                      )}

                      {/* Citations */}
                      {msg.naiveDocuments && msg.naiveDocuments.length > 0 && (
                        <div>
                          <div style={{ fontSize: "9px", fontWeight: 700, textTransform: "uppercase", color: "var(--text-muted)", marginBottom: "4px" }}>
                            Cited sources:
                          </div>
                          <div style={{ display: "flex", flexWrap: "wrap", gap: "4px" }}>
                            {Array.from(new Set(msg.naiveDocuments.map((d: any) => d.source))).map((src: any) => (
                              <span key={src} style={{ fontSize: "9px", padding: "2px 6px", borderRadius: "4px", backgroundColor: "rgba(255,255,255,0.05)", border: "1px solid var(--border-color)", color: "var(--color-primary)" }}>
                                {src}
                              </span>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Right Column: Self-Healing RAG */}
                  <div className="compare-pane" style={{ borderColor: "var(--color-success)", boxShadow: "0 0 10px rgba(0, 255, 135, 0.05)" }}>
                    <div className="compare-pane-header" style={{ color: "var(--color-success)" }}>
                      <span>Self-Healing RAG (Active Cycles)</span>
                      <span>⭐ Stateful</span>
                    </div>
                    <div style={{ padding: "12px", display: "flex", flexDirection: "column", gap: "10px" }}>
                      <div className="message-bubble" style={{ fontSize: "13px", backgroundColor: "rgba(255, 255, 255, 0.03)", border: "1px solid var(--border-color)" }}>
                        {renderMessageText(msg.text)}
                      </div>

                      {/* Telemetry info */}
                      {(msg.promptTokens !== undefined || msg.latency !== undefined) && (
                        <div style={{ display: "flex", alignItems: "center", gap: "10px", fontSize: "10px", color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>
                          <span>⏱️ {msg.latency ? `${msg.latency.toFixed(2)}s` : "0.00s"}</span>
                          <span>•</span>
                          <span>🎫 {((msg.promptTokens || 0) + (msg.completionTokens || 0)).toLocaleString()} tokens</span>
                          <span>•</span>
                          <span style={{ color: "var(--color-primary)" }}>💰 ${msg.totalCost ? msg.totalCost.toFixed(5) : "0.00000"}</span>
                        </div>
                      )}
                    </div>
                  </div>
                </div>

                {/* Inspect Path Button */}
                {msg.steps.length > 0 && (
                  <div className="execution-trace" onClick={(e) => e.stopPropagation()}>
                    <div className="execution-trace-header" onClick={(e) => toggleTrace(msg.id, e)}>
                      <span style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                        <Terminal size={12} />
                        Inspect Graph Path ({msg.steps.filter(s => !s.startsWith("refined_query:")).length} nodes visited)
                      </span>
                      {expandedTraceId === msg.id ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                    </div>
                    {expandedTraceId === msg.id && (
                      <div className="execution-trace-body">
                        {msg.steps
                          .filter(s => !s.startsWith("refined_query:"))
                          .map((step, idx) => {
                            let indicatorClass = "info";
                            let stepText = step.toUpperCase();
                            if (step === "retrieve") stepText = "Retrieved document chunks";
                            if (step === "grade_documents") {
                              const badGrades = msg.graderResults.filter(r => r.step === "grade_documents" && r.verdict.includes("no"));
                              stepText = badGrades.length > 0 ? `Document evaluation (${badGrades.length} irrelevant filtered)` : "Document evaluation (all relevant)";
                              indicatorClass = badGrades.length > 0 ? "warning" : "success";
                            }
                            if (step === "generate") {
                              const isHallucinated = msg.graderResults.some(r => r.step === "grade_hallucination" && r.verdict.includes("no"));
                              stepText = isHallucinated ? "Generated answer (Hallucination detected, healing active)" : "Generated answer (Approved)";
                              indicatorClass = isHallucinated ? "danger" : "success";
                            }
                            if (step === "grade_generation") {
                              stepText = "Audited generation via self-healing grader";
                              indicatorClass = "info";
                            }
                            if (step === "transform_query") {
                              const rq = msg.steps.find(s => s.startsWith("refined_query:"));
                              const queryText = rq ? rq.split("refined_query:")[1] : "";
                              stepText = `Reformulated search: "${queryText}"`;
                              indicatorClass = "warning";
                            }
                            if (step === "web_search") {
                              stepText = "Queried DuckDuckGo Search Index";
                              indicatorClass = "info";
                            }
                            return (
                              <div key={idx} className="trace-step">
                                <span className={`trace-step-indicator ${indicatorClass}`} />
                                <span className="trace-step-text">[{idx + 1}] {stepText}</span>
                              </div>
                            );
                          })}
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          }

          // Standard assistant message (compareMode is false)
          return (
            <div 
              key={msg.id} 
              className={`message-wrapper assistant`}
              onClick={() => onSelectMessage(msg)}
              style={{ cursor: "pointer" }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "11px", color: "var(--text-muted)", marginBottom: "4px", paddingLeft: "8px" }}>
                Self-Healing Agent <Bot size={10} style={{ color: "var(--color-primary)" }} />
              </div>
              <div className="message-bubble">
                {renderMessageText(msg.text)}
              </div>

              {(msg.promptTokens !== undefined || msg.latency !== undefined) && (
                <div style={{ display: "flex", alignItems: "center", gap: "10px", fontSize: "10px", color: "var(--text-muted)", marginTop: "6px", marginBottom: "4px", paddingLeft: "8px", fontFamily: "var(--font-mono)" }}>
                  <span>⏱️ {msg.latency ? `${msg.latency.toFixed(2)}s` : "0.00s"}</span>
                  <span>•</span>
                  <span>🎫 {((msg.promptTokens || 0) + (msg.completionTokens || 0)).toLocaleString()} tokens</span>
                  <span>•</span>
                  <span style={{ color: "var(--color-primary)" }}>💰 ${msg.totalCost ? msg.totalCost.toFixed(5) : "0.00000"}</span>
                </div>
              )}

              {msg.steps.length > 0 && (
                <div className="execution-trace" onClick={(e) => e.stopPropagation()}>
                  <div className="execution-trace-header" onClick={(e) => toggleTrace(msg.id, e)}>
                    <span style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                      <Terminal size={12} />
                      Inspect Graph Path ({msg.steps.filter(s => !s.startsWith("refined_query:")).length} nodes visited)
                    </span>
                    {expandedTraceId === msg.id ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                  </div>
                  {expandedTraceId === msg.id && (
                    <div className="execution-trace-body">
                      {msg.steps
                        .filter(s => !s.startsWith("refined_query:"))
                        .map((step, idx) => {
                          let indicatorClass = "info";
                          let stepText = step.toUpperCase();
                          if (step === "retrieve") stepText = "Retrieved document chunks";
                          if (step === "grade_documents") {
                            const badGrades = msg.graderResults.filter(r => r.step === "grade_documents" && r.verdict.includes("no"));
                            stepText = badGrades.length > 0 ? `Document evaluation (${badGrades.length} irrelevant filtered)` : "Document evaluation (all relevant)";
                            indicatorClass = badGrades.length > 0 ? "warning" : "success";
                          }
                          if (step === "generate") {
                            const isHallucinated = msg.graderResults.some(r => r.step === "grade_hallucination" && r.verdict.includes("no"));
                            stepText = isHallucinated ? "Generated answer (Hallucination detected, healing active)" : "Generated answer (Approved)";
                            indicatorClass = isHallucinated ? "danger" : "success";
                          }
                          if (step === "grade_generation") {
                            stepText = "Audited generation via self-healing grader";
                            indicatorClass = "info";
                          }
                          if (step === "transform_query") {
                            const rq = msg.steps.find(s => s.startsWith("refined_query:"));
                            const queryText = rq ? rq.split("refined_query:")[1] : "";
                            stepText = `Reformulated search: "${queryText}"`;
                            indicatorClass = "warning";
                          }
                          if (step === "web_search") {
                            stepText = "Queried DuckDuckGo Search Index";
                            indicatorClass = "info";
                          }
                          return (
                            <div key={idx} className="trace-step">
                              <span className={`trace-step-indicator ${indicatorClass}`} />
                              <span className="trace-step-text">[{idx + 1}] {stepText}</span>
                            </div>
                          );
                        })}
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
        {isLoading && !compareMode && (
          <div className="message-wrapper assistant">
            <div style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "11px", color: "var(--text-muted)", marginBottom: "4px", paddingLeft: "8px" }}>
              Self-Healing Agent <Bot size={10} style={{ color: "var(--color-primary)" }} />
            </div>
            <div className="message-bubble" style={{ color: "var(--text-muted)", fontStyle: "italic", display: "flex", alignItems: "center", gap: "8px" }}>
              <div className="status-dot loading" style={{ margin: 0 }} />
              {getLoaderText()}
            </div>
          </div>
        )}
        {isLoading && compareMode && (
          <div className="message-wrapper assistant" style={{ alignSelf: "stretch", maxWidth: "100%" }}>
            <div style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "11px", color: "var(--text-muted)", marginBottom: "4px", paddingLeft: "8px" }}>
              Self-Healing Agent <Bot size={10} style={{ color: "var(--color-primary)" }} />
            </div>
            <div className="chat-arena-split" style={{ marginBottom: "10px" }}>
              <div className="compare-pane">
                <div className="compare-pane-header">
                  <span>Naive RAG (Raw Direct)</span>
                  <span style={{ color: "var(--color-danger)", display: "flex", alignItems: "center", gap: "3px" }}>⚠️ Unaudited</span>
                </div>
                <div style={{ padding: "12px", display: "flex", flexDirection: "column", gap: "10px" }}>
                  {naiveResponse ? (
                    <div className="message-bubble" style={{ fontSize: "13px", backgroundColor: "rgba(255, 255, 255, 0.01)", border: "1px solid rgba(255,255,255,0.05)" }}>
                      {renderMessageText(naiveResponse)}
                    </div>
                  ) : (
                    <div className="message-bubble" style={{ color: "var(--text-muted)", fontStyle: "italic", display: "flex", alignItems: "center", gap: "8px", backgroundColor: "rgba(255, 255, 255, 0.01)", border: "1px solid rgba(255,255,255,0.05)" }}>
                      <div className="status-dot loading" style={{ margin: 0 }} />
                      {getLoaderText()}
                    </div>
                  )}
                </div>
              </div>
              <div className="compare-pane" style={{ borderColor: "var(--color-success)", boxShadow: "0 0 10px rgba(0, 255, 135, 0.05)" }}>
                <div className="compare-pane-header" style={{ color: "var(--color-success)" }}>
                  <span>Self-Healing RAG (Active Cycles)</span>
                  <span>⭐ Stateful</span>
                </div>
                <div style={{ padding: "12px", display: "flex", flexDirection: "column", gap: "10px" }}>
                  <div className="message-bubble" style={{ color: "var(--text-muted)", fontStyle: "italic", display: "flex", alignItems: "center", gap: "8px", backgroundColor: "rgba(255, 255, 255, 0.03)", border: "1px solid var(--border-color)" }}>
                    <div className="status-dot loading" style={{ margin: 0 }} />
                    {getLoaderText()}
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      {isPaused && (
        <div className="steer-panel" style={{
          margin: "12px 24px",
          padding: "16px",
          border: "1px solid rgba(255, 88, 88, 0.4)",
          borderRadius: "12px",
          backgroundColor: "rgba(255, 88, 88, 0.04)",
          display: "flex",
          flexDirection: "column",
          gap: "10px"
        }}>
          <div style={{ display: "flex", alignItems: "center", gap: "8px", color: "var(--color-danger)", fontWeight: "600", fontSize: "13px" }}>
            <span>⚠️ Validation Critique Loop Active</span>
          </div>
          <div style={{ fontSize: "11px", color: "var(--text-secondary)" }}>
            The Critic Agent detected an issue:
            <div style={{ marginTop: "4px", color: "var(--text-primary)", fontStyle: "italic", backgroundColor: "rgba(0,0,0,0.2)", padding: "8px", borderRadius: "6px", borderLeft: "2px solid var(--color-danger)" }}>
              "{currentCritique}"
            </div>
          </div>
          <div style={{ display: "flex", gap: "8px", marginTop: "4px" }}>
            <input
              type="text"
              value={steerPrompt}
              onChange={(e) => onSteerPromptChange(e.target.value)}
              placeholder="Inject corrective steering comments..."
              style={{
                flexGrow: 1,
                backgroundColor: "rgba(255,255,255,0.03)",
                border: "1px solid var(--border-color)",
                borderRadius: "8px",
                padding: "8px 12px",
                color: "var(--text-primary)",
                fontSize: "12px"
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  if (steerPrompt.trim()) onSteerSubmit(e);
                }
              }}
            />
            <button 
              type="button" 
              onClick={(e) => onSteerSubmit(e)}
              className="send-btn" 
              style={{ padding: "8px 14px", fontSize: "11px" }} 
              disabled={!steerPrompt.trim()}
            >
              Steer
            </button>
            <button 
              type="button" 
              onClick={onAutoCorrect} 
              style={{
                backgroundColor: "rgba(255, 255, 255, 0.05)",
                border: "1px solid var(--border-color)",
                borderRadius: "8px",
                padding: "8px 14px",
                color: "var(--text-primary)",
                fontSize: "11px",
                cursor: "pointer"
              }}
            >
              Auto-Correct
            </button>
          </div>
        </div>
      )}

      {/* Suggestion Dropdown */}
      {suggestions.length > 0 && (
        <div className="suggestions-dropdown">
          {suggestions.map((item, idx) => (
            <div 
              key={idx} 
              className="suggestion-item"
              onClick={() => {
                setInput(item);
                setSuggestions([]);
              }}
            >
              <Sparkles size={11} style={{ color: "var(--color-primary)", flexShrink: 0 }} />
              <span style={{ textOverflow: "ellipsis", overflow: "hidden", whiteSpace: "nowrap" }}>
                {item}
              </span>
            </div>
          ))}
        </div>
      )}

      {/* Thought Streaming terminal log */}
      <ThoughtTicker text={getThoughtString()} />

      <form onSubmit={handleSubmit} className="chat-input-container" style={{ position: "relative" }}>
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder={isPaused ? "Submit steering override above..." : "Ask a question..."}
          className="chat-input"
          disabled={isLoading || isPaused}
        />
        <button 
          type="submit" 
          className="send-btn" 
          disabled={isLoading || isPaused || !input.trim()}
        >
          <Send size={16} />
        </button>
      </form>
    </div>
  );
};

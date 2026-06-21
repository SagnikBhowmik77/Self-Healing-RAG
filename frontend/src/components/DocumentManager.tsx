import React, { useState, useRef } from "react";
import { FileText, Upload, Trash2, Loader2, FileCheck, AlertTriangle, X } from "lucide-react";

export interface DocumentInfo {
  filename: string;
  chunks_count: number;
  uploaded_at: number;
}

interface DocumentManagerProps {
  documents: DocumentInfo[];
  onUploadSuccess: () => void;
  onDeleteSuccess: () => void;
  apiUrl: string;
  hoveredSource: string | null;
  retrievedChunks?: any[];
  graderResults?: any[];
  onSuggestedQueryClick?: (query: string) => void;
}

export const DocumentManager: React.FC<DocumentManagerProps> = ({
  documents,
  onUploadSuccess,
  onDeleteSuccess,
  apiUrl,
  hoveredSource,
  retrievedChunks = [],
  graderResults = [],
  onSuggestedQueryClick
}) => {
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [viewerDocName, setViewerDocName] = useState<string | null>(null);
  const [viewerDocText, setViewerDocText] = useState<string | null>(null);
  const [viewerIntelligence, setViewerIntelligence] = useState<any | null>(null);
  const [isViewerLoading, setIsViewerLoading] = useState(false);
  const [viewerError, setViewerError] = useState<string | null>(null);

  const openDocViewer = async (filename: string) => {
    setViewerDocName(filename);
    setIsViewerLoading(true);
    setViewerDocText(null);
    setViewerError(null);
    try {
      const [textRes, intelRes] = await Promise.all([
        fetch(`${apiUrl}/documents/${encodeURIComponent(filename)}/text`),
        fetch(`${apiUrl}/documents/${encodeURIComponent(filename)}/intelligence`)
      ]);
      
      if (!textRes.ok) {
        throw new Error("Failed to fetch document text");
      }
      
      const textData = await textRes.json();
      setViewerDocText(textData.text);
      
      if (intelRes.ok) {
        const intelData = await intelRes.json();
        if (intelData.status === "complete") {
          setViewerIntelligence(intelData.data);
        }
      }
    } catch (err: any) {
      setViewerError(err.message || "Could not load document text");
    } finally {
      setIsViewerLoading(false);
    }
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      uploadFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      uploadFile(e.target.files[0]);
    }
  };

  const triggerFileInput = () => {
    fileInputRef.current?.click();
  };

  const uploadFile = async (file: File) => {
    const validTypes = [".pdf", ".txt", ".md"];
    const fileExt = file.name.substring(file.name.lastIndexOf(".")).toLowerCase();
    
    if (!validTypes.includes(fileExt)) {
      setUploadError("Invalid file type. Only PDF, TXT, or MD are supported.");
      return;
    }

    setIsUploading(true);
    setUploadError(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(`${apiUrl}/documents`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const errData = await response.json();
        throw new Error(errData.detail || "Upload failed");
      }

      onUploadSuccess();
    } catch (err: any) {
      setUploadError(err.message || "An error occurred during indexing");
    } finally {
      setIsUploading(false);
    }
  };

  const handleDelete = async (filename: string) => {
    if (!window.confirm(`Are you sure you want to remove '${filename}' from the vector store?`)) {
      return;
    }

    try {
      const response = await fetch(`${apiUrl}/documents/${encodeURIComponent(filename)}`, {
        method: "DELETE",
      });

      if (!response.ok) {
        throw new Error("Failed to delete document");
      }

      onDeleteSuccess();
    } catch (err: any) {
      alert(`Error deleting document: ${err.message}`);
    }
  };

  const formatTime = (timestamp: number) => {
    if (!timestamp) return "";
    const date = new Date(timestamp * 1000);
    return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  };

  return (
    <div className="doc-manager">
      <div>
        <div className="section-title">
          <FileText size={14} className="upload-zone-icon" />
          Knowledge Vector Index
        </div>
        
        {/* Drag and Drop Zone */}
        <div 
          className={`upload-zone ${isDragging ? "dragging" : ""}`}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={triggerFileInput}
        >
          <input 
            type="file" 
            ref={fileInputRef} 
            onChange={handleFileChange} 
            className="file-input"
            accept=".pdf,.txt,.md"
          />
          
          {isUploading ? (
            <>
              <Loader2 size={32} className="upload-zone-icon float-anim" style={{ animation: "spin 2s linear infinite", color: "var(--color-primary)" }} />
              <p>Extracting & Embedding Chunks...</p>
            </>
          ) : (
            <>
              <Upload size={32} className="upload-zone-icon" />
              <p>Drag & drop or click to upload</p>
              <span>Supports PDF, TXT, MD</span>
            </>
          )}
        </div>

        {uploadError && (
          <div style={{ display: "flex", gap: "8px", alignItems: "center", marginTop: "12px", padding: "10px", borderRadius: "8px", backgroundColor: "rgba(255, 88, 88, 0.1)", border: "1px solid rgba(255, 88, 88, 0.2)", fontSize: "12px", color: "var(--color-danger)" }}>
            <AlertTriangle size={14} style={{ flexShrink: 0 }} />
            <span>{uploadError}</span>
          </div>
        )}
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: "12px", flexGrow: 1, overflow: "hidden" }}>
        <h3 style={{ fontSize: "12px", fontWeight: "600", color: "var(--text-secondary)", display: "flex", justifyContent: "space-between" }}>
          <span>Indexed Sources</span>
          <span style={{ color: "var(--text-muted)", fontSize: "11px" }}>{documents.length} Files</span>
        </h3>
        
        <div className="doc-list">
          {documents.length === 0 ? (
            <div className="no-docs">
              <FileCheck size={24} style={{ color: "var(--text-muted)", marginBottom: "8px", opacity: 0.5 }} />
              <p>No documents indexed.</p>
              <span style={{ fontSize: "10px", color: "var(--text-muted)" }}>Upload a file to start RAG retrieval.</span>
            </div>
          ) : (
            documents.map((doc) => (
              <div 
                key={doc.filename} 
                className={`doc-item ${hoveredSource === doc.filename ? "highlighted" : ""}`}
                onClick={() => openDocViewer(doc.filename)}
              >
                <div className="doc-info">
                  <FileText size={16} style={{ color: "var(--color-primary)" }} />
                  <div style={{ minWidth: 0 }}>
                    <div className="doc-name" title={doc.filename}>{doc.filename}</div>
                    <span className="doc-meta">
                      {doc.chunks_count} chunks • {formatTime(doc.uploaded_at)}
                    </span>
                  </div>
                </div>
                
                <button 
                  onClick={(e) => {
                    e.stopPropagation();
                    handleDelete(doc.filename);
                  }}
                  className="doc-delete-btn"
                  title="Remove from vector store"
                >
                  <Trash2 size={14} />
                </button>
              </div>
            ))
          )}
        </div>
      </div>

      {viewerDocName && (
        <div className="doc-viewer-backdrop" onClick={() => setViewerDocName(null)}>
          <div className="doc-viewer-modal" onClick={(e) => e.stopPropagation()}>
            <div className="doc-viewer-header">
              <div className="doc-viewer-title">
                <FileText size={18} style={{ color: "var(--color-primary)" }} />
                <span>{viewerDocName}</span>
              </div>
              <button className="doc-viewer-close-btn" onClick={() => setViewerDocName(null)}>
                <X size={18} />
              </button>
            </div>
            <div className="doc-viewer-content">
              {isViewerLoading ? (
                <div style={{ display: "flex", flexDirection: "column", gap: "12px", alignItems: "center", justifyContent: "center", height: "100%" }}>
                  <Loader2 size={32} className="float-anim" style={{ animation: "spin 2s linear infinite", color: "var(--color-primary)" }} />
                  <p style={{ color: "var(--text-secondary)" }}>Loading content...</p>
                </div>
              ) : viewerError ? (
                <div style={{ display: "flex", flexDirection: "column", gap: "12px", alignItems: "center", justifyContent: "center", height: "100%", color: "var(--color-danger)" }}>
                  <AlertTriangle size={32} />
                  <p>{viewerError}</p>
                </div>
              ) : (
                <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
                  {viewerIntelligence && (
                    <div style={{ padding: "16px", backgroundColor: "rgba(0, 242, 254, 0.05)", borderRadius: "8px", border: "1px solid rgba(0, 242, 254, 0.2)" }}>
                      <h4 style={{ margin: "0 0 8px 0", color: "var(--color-primary)", fontSize: "12px", display: "flex", alignItems: "center", gap: "6px" }}>
                        ✨ AI Auto-Intelligence
                      </h4>
                      <p style={{ margin: "0 0 12px 0", fontSize: "12px", color: "var(--text-secondary)", lineHeight: "1.5" }}>
                        {viewerIntelligence.summary}
                      </p>
                      <div style={{ display: "flex", flexWrap: "wrap", gap: "8px" }}>
                        {viewerIntelligence.suggested_queries?.map((q: string, idx: number) => (
                          <button
                            key={idx}
                            onClick={() => {
                              if (onSuggestedQueryClick) {
                                onSuggestedQueryClick(q);
                                setViewerDocName(null);
                              }
                            }}
                            style={{
                              backgroundColor: "rgba(255,255,255,0.05)",
                              border: "1px solid var(--border-color)",
                              padding: "4px 10px",
                              borderRadius: "12px",
                              fontSize: "11px",
                              color: "var(--color-success)",
                              cursor: "pointer",
                              transition: "all 0.2s"
                            }}
                          >
                            Ask: {q}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                  
                  <div>
                    {(() => {
                      if (!viewerDocText) return null;
                      const paragraphs = viewerDocText.split(/\n\n+/);
                  return paragraphs.map((pText, idx) => {
                    const trimmed = pText.trim();
                    if (!trimmed) return null;

                    // Determine if cited
                    const isCited = retrievedChunks?.some(chunk => {
                      if (chunk.source !== viewerDocName) return false;
                      const cleanChunk = chunk.content.replace(/^\[Document Context:.*?\]\s*/, '').trim();
                      return cleanChunk.includes(trimmed) || trimmed.includes(cleanChunk) || 
                             (trimmed.length > 25 && cleanChunk.includes(trimmed.substring(0, 25)));
                    });

                    // Determine if critiqued
                    const isRelevanceFailed = graderResults?.some(res => 
                      res.step === "grade_documents" && 
                      res.verdict.toLowerCase().includes("no") && 
                      res.verdict.toLowerCase().includes(viewerDocName.toLowerCase())
                    );
                    
                    const isHallucinated = graderResults?.some(res =>
                      res.step === "grade_hallucination" &&
                      res.verdict.toLowerCase().includes("no")
                    );

                    const isCritiqued = (isRelevanceFailed && isCited) || (isHallucinated && isCited);

                    let className = "";
                    if (isCritiqued) {
                      className = "heatmap-critiqued";
                    } else if (isCited) {
                      className = "heatmap-referenced";
                    }

                    return (
                      <p key={idx} className={className} style={{ padding: "6px 8px", borderRadius: "4px" }}>
                        {pText}
                      </p>
                    );
                  });
                })()}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

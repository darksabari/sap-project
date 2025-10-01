import React, { useState } from "react";
import axios from "axios";
import "./App.css";

function App() {
  const [file, setFile] = useState(null);
  const [description, setDescription] = useState(""); // new state
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  // --- File upload & process ---
  const uploadAndProcess = async () => {
    if (!file) {
      alert("Please select a JSON file first");
      return;
    }
    setLoading(true);
    const formData = new FormData();
    formData.append("file", file);
    try {
      const res = await axios.post("http://localhost:8000/process", formData, {
        headers: { "Content-Type": "multipart/form-data" },
        timeout: 600000,
      });
      setResult(res.data.data || res.data);
    } catch (err) {
      console.error(err);
      alert("Error: " + (err?.response?.data?.detail || err.message));
    } finally {
      setLoading(false);
    }
  };

  // --- Description processing ---
  const processDescription = async () => {
    if (!description.trim()) {
      alert("Please enter a description");
      return;
    }
    setLoading(true);
    try {
      const formData = new FormData();
      formData.append("description", description); // match backend Form(...)
      const res = await axios.post("http://localhost:8000/process-text", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setResult([res.data.data]); // wrap in array for consistent UI
    } catch (err) {
      console.error(err);
      alert("Error: " + (err?.response?.data?.detail || err.message));
    } finally {
      setLoading(false);
    }
  };

  const downloadJSON = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "enriched.json";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="app-wrapper">
      {/* Left Panel */}
      <div className="left-panel">
        <img
          src="https://upload.wikimedia.org/wikipedia/commons/5/59/SAP_2011_logo.svg"
          alt="SAP Logo"
          className="sap-logo"
        />
        <h1 className="project-title">AI Spend Classification & Enrichment</h1>
      </div>

      {/* Right Panel */}
      <div className="right-panel">
        {/* --- JSON Upload Card --- */}
        <div className="card">
          <h2>Upload JSON File</h2>
          <p className="subtitle">
            Upload a JSON file to enrich and classify your spend data using AI.
          </p>

          <input
            type="file"
            accept="application/json"
            id="file-input"
            onChange={(e) => setFile(e.target.files[0])}
          />
          <label htmlFor="file-input" className="file-label">
            {file ? file.name : "Choose JSON File"}
          </label>

          <button className="primary-btn" onClick={uploadAndProcess} disabled={loading}>
            {loading ? "Processing..." : "Upload & Process"}
          </button>

          {result && (
            <div className="result-section">
              <div className="result-header">
                <h3>Processed Records: {result.length}</h3>
                <button className="secondary-btn" onClick={downloadJSON}>
                  Download JSON
                </button>
              </div>
              <div className="result-box">
                <pre>{JSON.stringify(result.slice(0, 200), null, 2)}</pre>
              </div>
            </div>
          )}
        </div>

        {/* --- Description Card --- */}
        <div className="card">
          <h2>Enter Description</h2>
          <textarea
            className="description-box"
            placeholder="Type a purchase description here..."
            value={description} // bind state
            onChange={(e) => setDescription(e.target.value)}
          ></textarea>
          <button className="primary-btn" onClick={processDescription} disabled={loading}>
            {loading ? "Processing..." : "Process Description"}
          </button>
        </div>
      </div>
    </div>
  );
}

export default App;

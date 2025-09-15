// frontend/src/App.jsx
import React, {useState} from "react";
import axios from "axios";

function App(){
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const uploadAndProcess = async () => {
    if (!file) { alert("Select a JSON file first"); return; }
    setLoading(true);
    const formData = new FormData();
    formData.append("file", file);
    try {
      const res = await axios.post("http://localhost:8000/process", formData, {
        headers: { "Content-Type": "multipart/form-data" },
        timeout: 600000
      });
      setResult(res.data.data || res.data);
    } catch (err) {
      console.error(err);
      alert("Error: " + (err?.response?.data?.detail || err.message));
    } finally {
      setLoading(false);
    }
  };

  const downloadJSON = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], {type: "application/json"});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "enriched.json";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div style={{ padding: 20 }}>
      <h1>AI Spend Classification & Enrichment</h1>
      <input type="file" accept="application/json" onChange={e => setFile(e.target.files[0])} />
      <button onClick={uploadAndProcess} disabled={loading} style={{marginLeft: 8}}>
        {loading ? "Processing..." : "Upload & Process"}
      </button>

      {result && (
        <div style={{marginTop:20}}>
          <h2>Processed ({result.length})</h2>
          <button onClick={downloadJSON}>Download JSON</button>
          <div style={{maxHeight: 400, overflow: "auto", background: "#f5f5f5", padding: 10, marginTop:10}}>
            <pre style={{textAlign: "left"}}>{JSON.stringify(result.slice(0,200), null, 2)}</pre>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;

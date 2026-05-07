import { useState } from "react";

function App() {

  const [file, setFile] = useState(null);
  const [result, setResult] = useState("");

  const handleUpload = async () => {

    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch("http://127.0.0.1:8000/predict", {
      method: "POST",
      body: formData
    });

    const data = await response.json();

    setResult(data.prediction);
  };

  return (
    <div style={{ padding: "40px" }}>
      <h1>Bird Drone Detection</h1>

      <input
        type="file"
        onChange={(e) => setFile(e.target.files[0])}
      />

      <br /><br />

      <button onClick={handleUpload}>
        Predict
      </button>

      <h2>{result}</h2>
    </div>
  );
}

export default App;
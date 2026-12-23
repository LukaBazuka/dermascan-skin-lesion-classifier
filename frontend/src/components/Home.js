import React, { useState, useRef } from 'react';
import axios from 'axios';
import './Home.css';

const Home = () => {
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState(null);
  const [selectedModel, setSelectedModel] = useState('');
  const [availableModels, setAvailableModels] = useState([]);
  const [similarImages, setSimilarImages] = useState([]);
  const [dragActive, setDragActive] = useState(false);
  const fileInputRef = useRef(null);

  // Dohvati dostupne modele
  React.useEffect(() => {
    const fetchModels = async () => {
      try {
        const response = await axios.get('http://localhost:8000/api/models/');
        const models = response.data.models;
        setAvailableModels(models);
        
        // Postavi prvi model kao default ako postoje modeli
        if (models.length > 0) {
          setSelectedModel(models[0].name);
        }
      } catch (error) {
        console.error('Greška pri dohvaćanju modela:', error);
      }
    };
    fetchModels();
  }, []);

  const handleFileSelect = (file) => {
    if (file && file.type.startsWith('image/')) {
      setSelectedFile(file);
      const reader = new FileReader();
      reader.onload = (e) => setPreview(e.target.result);
      reader.readAsDataURL(file);
      setResult(null);
    }
  };

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  };

  const handleFileInput = (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFileSelect(e.target.files[0]);
    }
  };

  const analyzeImage = async () => {
    if (!selectedFile) return;

    setIsAnalyzing(true);
    setResult(null);

    try {
      const formData = new FormData();
      formData.append('image', selectedFile);
      formData.append('model', selectedModel);

      // Koristi endpoint za odabrani model
      const endpoint = 'http://localhost:8000/api/analyze/selected-model/';

      const response = await axios.post(endpoint, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });

      setResult(response.data);

    } catch (error) {
      console.error('Greška pri analizi:', error);
      setResult({
        error: 'Greška pri analizi slike. Pokušajte ponovno.'
      });
    } finally {
      setIsAnalyzing(false);
    }
  };

  const resetAnalysis = () => {
    setSelectedFile(null);
    setPreview(null);
    setResult(null);

    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <div className="container">
      <div className="app-container">
        <div className="card">
          <div className="card-header">
            <i className="fas fa-camera"></i>
            Analizirajte madež
          </div>
          <div className="card-body">
            <div className="upload-container">
              <p>Prenesite jasnu fotografiju madeža za analizu</p>
              
              <div 
                className={`upload-area ${dragActive ? 'dragover' : ''}`}
                onDragEnter={handleDrag}
                onDragLeave={handleDrag}
                onDragOver={handleDrag}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
              >
                <div className="upload-icon">
                  <i className="fas fa-cloud-upload-alt"></i>
                </div>
                <p>Povucite i ispustite fotografiju ovdje</p>
                <p>ili</p>
                <input 
                  ref={fileInputRef}
                  type="file" 
                  accept="image/*" 
                  onChange={handleFileInput}
                  style={{ display: 'none' }}
                />
                <button className="btn" onClick={(e) => {
                  e.stopPropagation();
                  fileInputRef.current?.click();
                }}>
                  <i className="fas fa-search"></i> Odaberite datoteku
                </button>
              </div>
              
              {preview && (
                <div className="image-preview">
                  <img src={preview} alt="Preview" />
                  <button className="btn btn-secondary" onClick={resetAnalysis}>
                    <i className="fas fa-times"></i> Ukloni sliku
                  </button>
                </div>
              )}
              
              <div className="model-selection">
                <label htmlFor="model-select">Odaberite ML model:</label>
                <select 
                  id="model-select"
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value)}
                  className="model-select"
                >
                                     {availableModels.map(model => (
                     <option key={model.name} value={model.name}>
                       {model.name}
                     </option>
                   ))}
                </select>
              </div>
              
              <button 
                className="btn btn-secondary" 
                onClick={analyzeImage}
                disabled={!selectedFile || isAnalyzing}
              >
                <i className="fas fa-search"></i> 
                {isAnalyzing ? 'Analiziram...' : 'Analiziraj madež'}
              </button>
            </div>
          </div>
        </div>
        
        {result && !result.error && (
          <div className="card result-container">
            <div className="card-header">
              <i className="fas fa-chart-line"></i>
              Rezultati analize
            </div>
            <div className="card-body">
              <div className="result-content">
                <div className={`result-badge ${result.result === 'benign' ? 'benign-badge' : 'malignant-badge'}`}>
                  <i className={`fas ${result.result === 'benign' ? 'fa-check-circle' : 'fa-exclamation-triangle'}`}></i>
                  {result.result === 'benign' ? 'Vjerojatno benigni madež' : 'Potencijalno maligni madež'}
                </div>
                
                <p><strong>Točnost ove analize: {result.confidence.toFixed(1)}%</strong></p>
                <p><strong>Model: {result.model_used}</strong></p>
                <p><strong>Vrijeme analize: {result.analysis_time.toFixed(2)}s</strong></p>
                
                {/* Prikaži performanse modela ako su dostupne */}
                {result.model_performance && result.model_performance.performance && (
                  <div className="model-performance">
                    <h4><i className="fas fa-chart-bar"></i> Performanse modela:</h4>
                    <div className="performance-grid">
                      <div className="performance-item">
                        <span className="performance-label">Accuracy:</span>
                        <span className="performance-value">{(result.model_performance.performance.accuracy * 100).toFixed(1)}%</span>
                      </div>
                      <div className="performance-item">
                        <span className="performance-label">Precision:</span>
                        <span className="performance-value">{(result.model_performance.performance.precision * 100).toFixed(1)}%</span>
                      </div>
                      <div className="performance-item">
                        <span className="performance-label">Recall:</span>
                        <span className="performance-value">{(result.model_performance.performance.recall * 100).toFixed(1)}%</span>
                      </div>
                      <div className="performance-item">
                        <span className="performance-label">F1-Score:</span>
                        <span className="performance-value">{(result.model_performance.performance.f1 * 100).toFixed(1)}%</span>
                      </div>
                    </div>
                  </div>
                )}
                
                {result.result === 'malignant' ? (
                  <div className="warning-banner">
                    <i className="fas fa-heartbeat"></i>
                    Preporučujemo da se što prije posavjetujete s dermatologom za profesionalnu evaluaciju.
                  </div>
                ) : (
                  <p>Ipak, preporučujemo redovne kontrole i praćenje madeža na eventualne promjene.</p>
                )}
                
                <button className="btn" onClick={resetAnalysis}>
                  <i className="fas fa-plus"></i> Nova analiza
                </button>
              </div>
            </div>
          </div>
        )}
        
        {result && result.error && (
          <div className="card result-container">
            <div className="card-header">
              <i className="fas fa-exclamation-triangle"></i>
              Greška
            </div>
            <div className="card-body">
              <p className="error-message">{result.error}</p>
              <button className="btn" onClick={resetAnalysis}>
                <i className="fas fa-plus"></i> Pokušaj ponovno
              </button>
            </div>
          </div>
        )}
      </div>
      
      {similarImages.length > 0 && (
        <div className="card">
          <div className="card-header">
            <i className="fas fa-images"></i>
            Slične slike iz baze
          </div>
          <div className="card-body">
            <div className="similar-images-grid">
              {similarImages.map((img, index) => (
                <div key={img.id} className="similar-image-card">
                  <img src={img.image_url} alt={`Slična slika ${index + 1}`} />
                  <div className="similar-image-info">
                    <p><strong>Sličnost: {(img.similarity * 100).toFixed(1)}%</strong></p>
                    <p>Rezultat: {img.result}</p>
                    <p>Pouzdanost: {img.confidence.toFixed(1)}%</p>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
      
      <div className="warning-banner">
        <i className="fas fa-exclamation-triangle"></i>
        VAŽNO: Ova aplikacija nije zamjena za profesionalnu medicinsku dijagnozu. Uvijek se konzultirajte s dermatologom za točnu dijagnozu.
      </div>
      
      <div className="info-grid">
        <div className="info-card">
          <h3><i className="fas fa-rule"></i> ABCDE pravilo</h3>
          <ul>
            <li><strong>A</strong> - Asimetrija: Jedan pol madeža ne odgovara drugom</li>
            <li><strong>B</strong> - Rubovi: Neravni, nazubljeni ili nejasni rubovi</li>
            <li><strong>C</strong> - Boja: Nepravilna boja ili više nijansi</li>
            <li><strong>D</strong> - Promjer: Veći od 6mm (veličine gumice olovke)</li>
            <li><strong>E</strong> - Evolucija: Madež koji se mijenja tijekom vremena</li>
          </ul>
        </div>
        
        <div className="info-card">
          <h3><i className="fas fa-camera"></i> Savjeti za fotografiranje</h3>
          <ul>
            <li>Koristite prirodno osvjetljenje</li>
            <li>Osigurajte da je madež jasno fokusiran</li>
            <li>Držite kameru 10-15 cm od madeža</li>
            <li>Koristite neutralnu pozadinu bez uzorka</li>
            <li>Fotografirajte madež s različitih kutova</li>
          </ul>
        </div>
        
        <div className="info-card">
          <h3><i className="fas fa-first-aid"></i> Sljedeći koraci</h3>
          <ul>
            <li>Ne paničarite - mnogi madeževi su benigni</li>
            <li>Zakažite termin kod dermatologa</li>
            <li>Pratite madež i bilježite promjene</li>
            <li>Zaštitite se od sunca kremom za sunčanje</li>
          </ul>
        </div>
      </div>
    </div>
  );
};

export default Home;

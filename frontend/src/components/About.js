import React from 'react';
import './About.css';

const About = () => {
  return (
    <div className="container">
      <div className="card">
        <div className="card-header">
          <i className="fas fa-info-circle"></i>
          O DermaScan AI aplikaciji
        </div>
        <div className="card-body">
          <div className="about-content">
            <h2>Što je DermaScan AI?</h2>
            <p>
              DermaScan AI je napredna web aplikacija koja koristi tehnologiju strojnog učenja 
              za preliminarnu analizu madeža i otkrivanje potencijalno malignih promjena na koži. 
              Aplikacija je dizajnirana kao pomoćni alat za korisnike koji žele brzo procijeniti 
              svoje madeževe prije posjete dermatologu.
            </p>
            
            <h3>Kako funkcionira?</h3>
            <p>
              Aplikacija koristi različite algoritme strojnog učenja za analizu fotografija madeža:
            </p>
            
            <div className="features-grid">
              <div className="feature-item">
                <div className="feature-icon">
                  <i className="fas fa-brain"></i>
                </div>
                <h4>Ensemble Modeli</h4>
                <p>Kombinira više različitih ML algoritama za najprecizniju analizu</p>
              </div>
              
              <div className="feature-item">
                <div className="feature-icon">
                  <i className="fas fa-tree"></i>
                </div>
                <h4>Decision Trees</h4>
                <p>Stabla odluke za klasifikaciju na temelju značajki</p>
              </div>
              
              <div className="feature-item">
                <div className="feature-icon">
                  <i className="fas fa-chart-bar"></i>
                </div>
                <h4>Random Forest</h4>
                <p>Skup stabala odluke za robusnu klasifikaciju</p>
              </div>
              
              <div className="feature-item">
                <div className="feature-icon">
                  <i className="fas fa-chart-pie"></i>
                </div>
                <h4>Naive Bayes</h4>
                <p>Probabilistički klasifikator za analizu</p>
              </div>
              
              <div className="feature-item">
                <div className="feature-icon">
                  <i className="fas fa-object-group"></i>
                </div>
                <h4>SVM</h4>
                <p>Klasifikator koji je na testu propustio najmanje malignih slučajeva</p>
              </div>
            </div>
            
            <h3>Ključne značajke</h3>
            <ul className="features-list">
              <li><strong>Brza analiza:</strong> Rezultati u nekoliko sekundi</li>
              <li><strong>Više modela:</strong> Biranje između različitih ML algoritama</li>
              <li><strong>Slične slike:</strong> Pronalazak 3 najsličnije slike iz baze</li>
              <li><strong>Pouzdanost:</strong> Prikaz točnosti svake analize</li>
              <li><strong>Privatnost:</strong> Slike se spremaju lokalno, u mapu backend/media na računalu na kojem se aplikacija izvodi</li>
              <li><strong>Responsive dizajn:</strong> Radi na svim uređajima</li>
            </ul>
            
            <div className="warning-banner">
              <i className="fas fa-exclamation-triangle"></i>
              <strong>VAŽNO:</strong> Ova aplikacija pruža samo preliminarne informacije i 
              ne smije se koristiti kao zamjena za liječničku dijagnozu. Uvijek se 
              konzultirajte s dermatologom za točnu evaluaciju.
            </div>
            
            <h3>Tehnički detalji</h3>
            <p>
              Aplikacija je izgrađena koristeći moderne web tehnologije:
            </p>
            <ul className="tech-list">
              <li><strong>Backend:</strong> Django REST framework s Python ML bibliotekama</li>
              <li><strong>Frontend:</strong> React.js s modernim CSS stilovima</li>
              <li><strong>ML:</strong> Scikit-learn, OpenCV, NumPy</li>
              <li><strong>Baza podataka:</strong> SQLite s Django ORM</li>
              <li><strong>API:</strong> RESTful API za komunikaciju</li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
};

export default About;

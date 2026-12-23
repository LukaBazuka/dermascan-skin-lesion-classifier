import React from 'react';
import './ABCDE.css';

const ABCDE = () => {
  const abcdeRules = [
    {
      letter: 'A',
      name: 'Asimetrija',
      description: 'Jedan pol madeža ne odgovara drugom',
      details: 'Benigni madeževi su obično simetrični i okrugli. Ako nacrtate liniju kroz sredinu madeža, oba pola bi trebala biti slična.',
      examples: ['Asimetrični oblik', 'Nepravilne ivice', 'Jedan pol veći od drugog'],
      image: '🔴'
    },
    {
      letter: 'B',
      name: 'Rubovi',
      description: 'Neravni, nazubljeni ili nejasni rubovi',
      details: 'Benigni madeževi imaju glatke, jasno definirane rubove. Maligni madeževi često imaju neravne, nazubljene ili nejasne rubove.',
      examples: ['Nazubljeni rubovi', 'Nejasne granice', 'Neravne ivice'],
      image: '⚫'
    },
    {
      letter: 'C',
      name: 'Boja',
      description: 'Nepravilna boja ili više nijansi',
      details: 'Benigni madeževi obično imaju jedinstvenu, jednoličnu boju. Više nijansi ili nepravilna boja mogu ukazivati na problem.',
      examples: ['Više boja', 'Nepravilne mrlje', 'Promjena boje'],
      image: '🎨'
    },
    {
      letter: 'D',
      name: 'Promjer',
      description: 'Veći od 6mm (veličine gumice olovke)',
      details: 'Madeževi veći od 6mm (otprilike veličine gumice olovke) trebaju pažljivije praćenje. Veći madeževi imaju veći rizik.',
      examples: ['Veći od 6mm', 'Raste tijekom vremena', 'Promjena veličine'],
      image: '📏'
    },
    {
      letter: 'E',
      name: 'Evolucija',
      description: 'Madež koji se mijenja tijekom vremena',
      details: 'Bilo kakva promjena u veličini, obliku, boji ili simptomima madeža je važan znak upozorenja.',
      examples: ['Promjena veličine', 'Promjena boje', 'Novi simptomi'],
      image: '📈'
    }
  ];

  return (
    <div className="container">
      <div className="card">
        <div className="card-header">
          <i className="fas fa-book-medical"></i>
          ABCDE pravilo za samopregled madeža
        </div>
        <div className="card-body">
          <div className="abcde-intro">
            <h2>ABCDE pravilo</h2>
            <p>
              ABCDE pravilo je standardizirana metoda za samopregled madeža koja pomaže 
              u prepoznavanju potencijalno malignih promjena. Svako slovo predstavlja 
              ključnu karakteristiku na koju trebate paziti.
            </p>
            
            <div className="warning-banner">
              <i className="fas fa-exclamation-triangle"></i>
              <strong>VAŽNO:</strong> Ovo pravilo je samo vodič za samopregled. 
              Ako primijetite bilo koju od ovih karakteristika, obavezno se posavjetujte s dermatologom.
            </div>
          </div>
          
          <div className="abcde-grid">
            {abcdeRules.map((rule) => (
              <div key={rule.letter} className="abcde-card">
                <div className="abcde-header">
                  <div className="abcde-letter">{rule.letter}</div>
                  <div className="abcde-title">
                    <h3>{rule.name}</h3>
                    <p className="abcde-subtitle">{rule.description}</p>
                  </div>
                  <div className="abcde-icon">{rule.image}</div>
                </div>
                
                <div className="abcde-content">
                  <p className="abcde-details">{rule.details}</p>
                  
                  <div className="abcde-examples">
                    <h4>Primjeri:</h4>
                    <ul>
                      {rule.examples.map((example, index) => (
                        <li key={index}>{example}</li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>
            ))}
          </div>
          
          <div className="abcde-tips">
            <h3>Savjeti za samopregled</h3>
            <div className="tips-grid">
              <div className="tip-item">
                <div className="tip-icon">
                  <i className="fas fa-calendar-alt"></i>
                </div>
                <h4>Redoviti pregled</h4>
                <p>Pregledajte svoje madeževe mjesečno, posebno nakon sunčanja</p>
              </div>
              
              <div className="tip-item">
                <div className="tip-icon">
                  <i className="fas fa-camera"></i>
                </div>
                <h4>Fotografiranje</h4>
                <p>Fotografirajte madeževe za praćenje promjena tijekom vremena</p>
              </div>
              
              <div className="tip-item">
                <div className="tip-icon">
                  <i className="fas fa-ruler"></i>
                </div>
                <h4>Mjerenje</h4>
                <p>Mjeriте veličinu madeža i bilježite promjene</p>
              </div>
              
              <div className="tip-item">
                <div className="tip-icon">
                  <i className="fas fa-user-md"></i>
                </div>
                <h4>Profesionalna evaluacija</h4>
                <p>Redovito se pregledavajte kod dermatologa</p>
              </div>
            </div>
          </div>
          
          <div className="abcde-warning">
            <div className="warning-content">
              <h3>Kada se obratiti liječniku?</h3>
              <ul>
                <li>Bilo kakva promjena u ABCDE karakteristikama</li>
                <li>Novi madež koji se pojavio nakon 30. godine</li>
                <li>Madež koji svrbi, boli ili krvari</li>
                <li>Porodična povijest melanoma</li>
                <li>Više od 50 madeža na tijelu</li>
              </ul>
              
              <div className="emergency-info">
                <p><strong>Hitno:</strong> Ako madež krvari, boli ili se brzo mijenja, 
                odmah se obratite liječniku!</p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default ABCDE;

import React from 'react';
import './Contact.css';

const Contact = () => {
  return (
    <div className="container">
      <div className="card">
        <div className="card-header">
          <i className="fas fa-envelope"></i>
          Kontakt informacije
        </div>
        <div className="card-body">
          <div className="contact-content">
            <h2>Kontaktirajte nas</h2>
            <p>
              Imate pitanja o DermaScan AI aplikaciji? Želite li saznati više o 
              tehnologiji strojnog učenja u medicini? Slobodno nas kontaktirajte.
            </p>
            
            <div className="contact-grid">
              <div className="contact-info">
                <h3>Informacije o projektu</h3>
                <div className="info-item">
                  <div className="info-icon">
                    <i className="fas fa-graduation-cap"></i>
                  </div>
                  <div className="info-content">
                    <h4>Diplomski rad</h4>
                    <p>DermaScan AI - Web aplikacija za otkrivanje malignih i benignih madeža primjenom strojnog učenja</p>
                  </div>
                </div>
                
                <div className="info-item">
                  <div className="info-icon">
                    <i className="fas fa-university"></i>
                  </div>
                  <div className="info-content">
                    <h4>Fakultet</h4>
                    <p>FERIT - Fakultet elektrotehnike, računarstva i informacijskih tehnologija</p>
                  </div>
                </div>
                
                <div className="info-item">
                  <div className="info-icon">
                    <i className="fas fa-user-graduate"></i>
                  </div>
                  <div className="info-content">
                    <h4>Student</h4>
                    <p>Luka Ćavar</p>
                  </div>
                </div>
                
                <div className="info-item">
                  <div className="info-icon">
                    <i className="fas fa-calendar"></i>
                  </div>
                  <div className="info-content">
                    <h4>Godina</h4>
                    <p>2026</p>
                  </div>
                </div>
              </div>
              
              <div className="contact-form">
                <h3>Pošaljite nam poruku</h3>
                <form className="form">
                  <div className="form-group">
                    <label htmlFor="name">Ime i prezime</label>
                    <input 
                      type="text" 
                      id="name" 
                      name="name" 
                      placeholder="Unesite svoje ime i prezime"
                      className="form-input"
                    />
                  </div>
                  
                  <div className="form-group">
                    <label htmlFor="email">Email adresa</label>
                    <input 
                      type="email" 
                      id="email" 
                      name="email" 
                      placeholder="Unesite svoju email adresu"
                      className="form-input"
                    />
                  </div>
                  
                  <div className="form-group">
                    <label htmlFor="subject">Predmet</label>
                    <select id="subject" name="subject" className="form-input">
                      <option value="">Odaberite predmet</option>
                      <option value="general">Opća pitanja</option>
                      <option value="technical">Tehnička pitanja</option>
                      <option value="medical">Medicinska pitanja</option>
                      <option value="feedback">Povratne informacije</option>
                      <option value="other">Ostalo</option>
                    </select>
                  </div>
                  
                  <div className="form-group">
                    <label htmlFor="message">Poruka</label>
                    <textarea 
                      id="message" 
                      name="message" 
                      rows="5"
                      placeholder="Unesite svoju poruku..."
                      className="form-input"
                    ></textarea>
                  </div>
                  
                  <button type="submit" className="btn">
                    <i className="fas fa-paper-plane"></i>
                    Pošalji poruku
                  </button>
                </form>
              </div>
            </div>
            
            <div className="disclaimer">
              <div className="disclaimer-content">
                <h3>Važne napomene</h3>
                <ul>
                  <li>Ova aplikacija je razvijena kao dio diplomskog rada i nije namijenjena komercijalnoj upotrebi</li>
                  <li>Rezultati analize su preliminarni i ne smiju se koristiti kao zamjena za liječničku dijagnozu</li>
                  <li>Za medicinske savjete uvijek se konzultirajte s kvalificiranim zdravstvenim radnicima</li>
                  <li>Modeli nisu klinički validirani i služe samo u edukacijske svrhe</li>
                </ul>
              </div>
            </div>
            
            <div className="resources">
              <h3>Korisni resursi</h3>
              <div className="resources-grid">
                <div className="resource-item">
                  <div className="resource-icon">
                    <i className="fas fa-book-medical"></i>
                  </div>
                  <h4>Medicinska literatura</h4>
                  <p>Preporučena literatura o dermatologiji i melanoma</p>
                </div>
                
                <div className="resource-item">
                  <div className="resource-icon">
                    <i className="fas fa-globe"></i>
                  </div>
                  <h4>Online resursi</h4>
                  <p>Pouzdani web stranice o zdravlju kože</p>
                </div>
                
                <div className="resource-item">
                  <div className="resource-icon">
                    <i className="fas fa-phone"></i>
                  </div>
                  <h4>Hitne linije</h4>
                  <p>Kontakt informacije za hitne medicinske slučajeve</p>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default Contact;

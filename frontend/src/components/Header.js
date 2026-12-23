import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import './Header.css';

const Header = () => {
  const location = useLocation();

  const isActive = (path) => {
    return location.pathname === path;
  };

  return (
    <header className="header">
      <div className="container">
        <div className="logo">
          <div className="logo-icon">
            <i className="fas fa-microscope"></i>
          </div>
          <span>DermaScan AI</span>
        </div>
        <nav className="nav">
          <ul className="nav-list">
            <li className="nav-item">
              <Link to="/" className={`nav-link ${isActive('/') ? 'active' : ''}`}>
                <i className="fas fa-home"></i> Početna
              </Link>
            </li>
            <li className="nav-item">
              <Link to="/about" className={`nav-link ${isActive('/about') ? 'active' : ''}`}>
                <i className="fas fa-info-circle"></i> O aplikaciji
              </Link>
            </li>
            <li className="nav-item">
              <Link to="/abcde" className={`nav-link ${isActive('/abcde') ? 'active' : ''}`}>
                <i className="fas fa-book-medical"></i> ABCDE pravilo
              </Link>
            </li>
            <li className="nav-item">
              <Link to="/contact" className={`nav-link ${isActive('/contact') ? 'active' : ''}`}>
                <i className="fas fa-envelope"></i> Kontakt
              </Link>
            </li>
          </ul>
        </nav>
      </div>
    </header>
  );
};

export default Header;

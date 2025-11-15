import React, { useState, useEffect } from 'react';
import './App.css';
import LandingPage from './components/LandingPage';
import ChatInterface from './components/ChatInterface';
import QuizInterface from './components/QuizInterface';
import ReasoningInterface from './components/ReasoningInterface';
import ExplainInterface from './components/ExplainInterface';
import ReportInterface from './components/ReportInterface';
import SessionPage from './components/SessionPage';

function App() {
  const [currentView, setCurrentView] = useState('session'); // Start with session creation
  const [sessionId, setSessionId] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleLogout = async () => {
    if (sessionId) {
      try {
        await fetch(`http://localhost:8000/conversation/session/${sessionId}`, {
          method: 'DELETE',
        });
      } catch (error) {
        console.error('Error deleting session:', error);
      }
    }
    setSessionId(null);
    setCurrentView('session'); // Go back to session creation page
  };

  const renderCurrentView = () => {
    switch (currentView) {
      case 'session':
        return (
          <SessionPage
            setSessionId={setSessionId}
            onError={(msg) => setError(msg)}
          />
        );
      case 'chat':
        return (
          <ChatInterface
            sessionId={sessionId}
            onError={(msg) => setError(msg)}
            isLoading={isLoading}
            setIsLoading={setIsLoading}
          />
        );
      case 'quiz':
        return (
          <QuizInterface
            sessionId={sessionId}
            onError={(msg) => setError(msg)}
            isLoading={isLoading}
            setIsLoading={setIsLoading}
          />
        );
      case 'reasoning':
        return (
          <ReasoningInterface
            sessionId={sessionId}
            onError={(msg) => setError(msg)}
            isLoading={isLoading}
            setIsLoading={setIsLoading}
          />
        );
      case 'explain':
        return (
          <ExplainInterface
            sessionId={sessionId}
            onError={(msg) => setError(msg)}
            isLoading={isLoading}
            setIsLoading={setIsLoading}
          />
        );
      case 'report':
        return (
          <ReportInterface
            sessionId={sessionId}
            onError={(msg) => setError(msg)}
            isLoading={isLoading}
            setIsLoading={setIsLoading}
          />
        );
      case 'landing':
        return <LandingPage setCurrentView={setCurrentView} />;
      default:
        return <LandingPage setCurrentView={setCurrentView} />;
    }
  };

  // When session is created, automatically navigate to landing page
  useEffect(() => {
    if (sessionId && currentView === 'session') {
      setCurrentView('landing');
    }
  }, [sessionId, currentView]);

  return (
    <div className="app">
      {error && (
        <div className="error-banner">
          {error}
          <button onClick={() => setError(null)} className="close-btn">×</button>
        </div>
      )}
      <header className="app-header">
        <div className="header-content">
          <h1>Human Anatomy Basics Education RAG</h1>
          {sessionId && (
            <div className="session-info">
              <span>Session: {sessionId.substring(0, 8)}...</span>
              <button onClick={handleLogout} className="logout-btn">Logout</button>
            </div>
          )}
        </div>
        {sessionId && (
          <nav className="main-nav">
            <button
              className={`nav-btn ${currentView === 'chat' ? 'active' : ''}`}
              onClick={() => setCurrentView('chat')}
            >
              Chat
            </button>
            <button
              className={`nav-btn ${currentView === 'quiz' ? 'active' : ''}`}
              onClick={() => setCurrentView('quiz')}
            >
              Quiz
            </button>
            <button
              className={`nav-btn ${currentView === 'reasoning' ? 'active' : ''}`}
              onClick={() => setCurrentView('reasoning')}
            >
              Reasoning
            </button>
            <button
              className={`nav-btn ${currentView === 'explain' ? 'active' : ''}`}
              onClick={() => setCurrentView('explain')}
            >
              Explain
            </button>
            <button
              className={`nav-btn ${currentView === 'report' ? 'active' : ''}`}
              onClick={() => setCurrentView('report')}
            >
              Export PDF
            </button>
          </nav>
        )}
      </header>
      <main className="app-main">
        {renderCurrentView()}
      </main>
    </div>
  );
}

export default App;
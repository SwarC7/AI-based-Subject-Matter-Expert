import React, { useState, useEffect } from 'react';

const SessionPage = ({ setSessionId, onError }) => {
  const [isCreating, setIsCreating] = useState(true);

  useEffect(() => {
    const createSession = async () => {
      try {
        // Try to create a session via the API using the correct endpoint
        const response = await fetch('http://localhost:8000/chat/new_session', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
        });
        
        if (response.ok) {
          const data = await response.json();
          setSessionId(data.session_id);
        } else {
          throw new Error('Failed to create session via API');
        }
      } catch (error) {
        console.error('Error creating session:', error);
        // Fallback to generating a random session ID
        const randomSessionId = 'session_' + Math.random().toString(36).substr(2, 9);
        setSessionId(randomSessionId);
        onError && onError('Using temporary session. Backend may not be available.');
      } finally {
        setIsCreating(false);
      }
    };

    createSession();
  }, [setSessionId, onError]);

  return (
    <div className="session-page">
      <div className="session-content">
        <h1>Setting up your session...</h1>
        {isCreating ? (
          <div className="loading">
            <div className="spinner"></div>
            <p>Creating your learning environment</p>
          </div>
        ) : (
          <div className="session-ready">
            <p>✅ Session ready! You can now explore the features.</p>
            <p className="session-info">Your session is secure and will help track your learning progress.</p>
          </div>
        )}
      </div>
    </div>
  );
};

export default SessionPage;
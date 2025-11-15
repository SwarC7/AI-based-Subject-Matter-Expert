import React, { useState } from 'react';

const ReportInterface = ({ sessionId, onError, isLoading, setIsLoading }) => {
  const [email, setEmail] = useState('');
  const [response, setResponse] = useState('');
  const [showResults, setShowResults] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!email.trim() || !sessionId || isLoading) return;

    setIsLoading(true);
    setShowResults(false);

    try {
      const response = await fetch('http://localhost:8000/report/', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          session_id: sessionId,
          email: email
        }),
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || 'Failed to generate report');
      }

      const data = await response.json();
      setResponse(data);
      setShowResults(true);
    } catch (error) {
      console.error('Report error:', error);
      onError(error.message);
    } finally {
      setIsLoading(false);
    }
  };

  const resetForm = () => {
    setEmail('');
    setResponse('');
    setShowResults(false);
  };

  return (
    <div className="interface-container">
      <h2>Export PDF</h2>
      <p>Export your human anatomy learning session to a PDF report via email.</p>

      <form onSubmit={handleSubmit}>
        <div className="form-group">
          <label htmlFor="email">Email Address:</label>
          <input
            type="email"
            id="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="Enter your email address"
            required
          />
        </div>
        
        <div className="button-group">
          <button type="submit" className="submit-btn" disabled={isLoading}>
            {isLoading ? 'Generating Report...' : 'Generate Report'}
          </button>
          <button type="button" className="reset-btn" onClick={resetForm}>
            Reset
          </button>
        </div>
      </form>

      {showResults && (
        <div className="result-container">
          <div className="result-title">Report Status</div>
          <div className="result-content">
            <p><strong>Message:</strong> {response.message || response.summary}</p>
            <p><strong>Email Sent:</strong> {response.email_sent ? 'Yes' : 'No'}</p>
            {response.topic && <p><strong>Topic:</strong> {response.topic}</p>}
          </div>
        </div>
      )}
    </div>
  );
};

export default ReportInterface;
import React, { useState } from 'react';

const ReasoningInterface = ({ sessionId, onError, isLoading, setIsLoading }) => {
  const [query, setQuery] = useState('');
  const [response, setResponse] = useState('');
  const [steps, setSteps] = useState([]);
  const [showResults, setShowResults] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!query.trim() || isLoading) return;

    setIsLoading(true);
    setShowResults(false);

    try {
      const response = await fetch('http://localhost:8000/reasoning/', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          query: query,
          session_id: sessionId
        }),
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || 'Failed to get reasoning');
      }

      const data = await response.json();
      setResponse(data.response);
      setSteps(data.reasoning_steps || []);
      setShowResults(true);
    } catch (error) {
      console.error('Reasoning error:', error);
      onError(error.message);
    } finally {
      setIsLoading(false);
    }
  };

  const resetForm = () => {
    setQuery('');
    setResponse('');
    setSteps([]);
    setShowResults(false);
  };

  // Function to format text by removing ** and other formatting, and processing into structured content
  const formatText = (text) => {
    let processedText = text || '';

    // Remove ** and other markdown symbols
    processedText = processedText.replace(/\*\*/g, '');

    // Split by common heading markers (Step X, Conclusion, etc.)
    const sections = [];
    const sectionRegex = /(Step \d+|Step [1-9][0-9]?|[A-Za-z ]+:)/g;
    const parts = processedText.split(sectionRegex);

    let currentSection = '';
    for (let i = 0; i < parts.length; i++) {
      if (i % 2 === 0) {
        // Content part
        if (parts[i].trim()) {
          currentSection += parts[i];
        }
      } else {
        // Heading part
        if (currentSection.trim()) {
          sections.push({ type: 'content', content: currentSection.trim() });
        }
        sections.push({ type: 'heading', content: parts[i].trim() });
        currentSection = '';
      }
    }
    if (currentSection.trim()) {
      sections.push({ type: 'content', content: currentSection.trim() });
    }

    return sections;
  };

  return (
    <div className="interface-container">
      <h2>Multi-Step Reasoning</h2>
      <p>Get detailed, step-by-step reasoning for complex human anatomy questions.</p>

      <form onSubmit={handleSubmit}>
        <div className="form-group">
          <label htmlFor="query">Question:</label>
          <input
            type="text"
            id="query"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Enter your human anatomy reasoning question"
            required
          />
        </div>

        <div className="button-group">
          <button type="submit" className="submit-btn" disabled={isLoading}>
            {isLoading ? 'Analyzing...' : 'Get Reasoning'}
          </button>
          <button type="button" className="reset-btn" onClick={resetForm}>
            Reset
          </button>
        </div>
      </form>

      {showResults && (
        <div className="result-container">
          <div className="result-title">Step-by-Step Reasoning</div>

          <div className="reasoning-steps">
            {steps.length > 0 ? (
              steps.map((step, index) => {
                const formattedSections = formatText(step.content);
                return (
                  <div key={index} className="reasoning-step-item">
                    <h4 className="step-header">Step {step.step_number}</h4>
                    <div className="step-content">
                      {formattedSections.map((section, secIndex) =>
                        section.type === 'heading' ? (
                          <div key={secIndex} className="step-subheading">
                            <strong>{section.content}</strong>
                          </div>
                        ) : (
                          <div key={secIndex} className="step-text">
                            {section.content.split('\n').map((line, lineIndex) => (
                              <div key={lineIndex} className="line-break">
                                {line.trim() || <br />}
                              </div>
                            ))}
                          </div>
                        )
                      )}
                    </div>
                  </div>
                );
              })
            ) : (
              <div className="reasoning-full">
                <div className="reasoning-structured">
                  {formatText(response).map((section, index) =>
                    section.type === 'heading' ? (
                      <h3 key={index} className="structured-heading">
                        {section.content}
                      </h3>
                    ) : (
                      <div key={index} className="structured-content">
                        {section.content.split('\n').map((line, lineIndex) => (
                          <div key={lineIndex} className="structured-line">
                            {line.trim() || <br />}
                          </div>
                        ))}
                      </div>
                    )
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Only show conclusion separately if steps are present */}
          {steps.length > 0 && response && (
            <div className="reasoning-conclusion">
              <h3 className="conclusion-title">Conclusion</h3>
              <div className="conclusion-content">
                {formatText(response).map((section, index) =>
                  section.type === 'heading' ? (
                    <strong key={index} className="conclusion-subheading">{section.content}</strong>
                  ) : (
                    <div key={index} className="conclusion-text">
                      {section.content.split('\n').map((line, lineIndex) => (
                        <div key={lineIndex} className="conclusion-line">
                          {line.trim() || <br />}
                        </div>
                      ))}
                    </div>
                  )
                )}
              </div>
            </div>
          )}

          ))}
        </div>
      )}
    </div>
  );
};

export default ReasoningInterface;
import React, { useState } from 'react';

const ExplainInterface = ({ sessionId, onError, isLoading, setIsLoading }) => {
  const [topic, setTopic] = useState('');
  const [difficulty, setDifficulty] = useState('intermediate');
  const [response, setResponse] = useState('');
  const [showResults, setShowResults] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!topic.trim() || isLoading) return;

    setIsLoading(true);
    setShowResults(false);

    try {
      const response = await fetch('http://localhost:8000/explain/', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          topic: topic,
          difficulty: difficulty,
          session_id: sessionId
        }),
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || 'Failed to get explanation');
      }

      const data = await response.json();
      // Store the complete response object which may include sources
      setResponse(data);
      setShowResults(true);
    } catch (error) {
      console.error('Explanation error:', error);
      onError(error.message);
    } finally {
      setIsLoading(false);
    }
  };

  const resetForm = () => {
    setTopic('');
    setDifficulty('intermediate');
    setResponse('');
    setShowResults(false);
  };

  // Function to parse and format the response text with structured content
  const parseAndFormatResponse = (responseObj) => {
    // Handle both string and object responses
    let content, sources = [];

    if (typeof responseObj === 'string') {
      content = responseObj;
    } else if (responseObj && typeof responseObj === 'object') {
      content = responseObj.content || responseObj.response || responseObj;
      sources = responseObj.sources || [];
    } else {
      content = '';
    }

    if (!content) return [];

    // Clean the text for processing
    let cleanText = content.replace(/\*\*/g, '') // Remove bold markers
                       .replace(/---/g, '') // Remove horizontal dividers
                       .replace(/###/g, '') // Remove header markers
                       .replace(/\r\n/g, '\n') // Normalize line endings
                       .trim();

    // Split into logical blocks based on common section indicators
    const lines = cleanText.split('\n');
    const sections = [];
    let currentSection = null;

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();

      // Check if this line is a section header
      if (line.match(/^\d+\.\s*[A-Za-z\s/]+:/) || // Matches "1. Definition/Overview:"
          line.match(/^[\d]+\. [A-Za-z\s/]+/) ||  // Matches "1. Definition/Overview" (without colon)
          line.match(/^[A-Za-z\s/]+:$/) ||        // Matches "Definition/Overview:"
          line.includes('Definition/Overview') ||
          line.includes('Anatomy/Structure') ||
          line.includes('Physiology/Mechanism') ||
          line.includes('Clinical Significance') ||
          line.includes('Main Points') ||
          line.includes('Overview') ||
          line.includes('Key Points') ||
          line.includes('Summary')) {

        // Finalize previous section if exists
        if (currentSection && currentSection.title && currentSection.content.trim()) {
          // Add sources to the previous section
          currentSection.sources = sources;
          sections.push({ ...currentSection });
        }

        // Create new section
        let sectionTitle = line.replace(/:$/, '').trim(); // Remove trailing colon
        if (sectionTitle.includes('.')) {
          sectionTitle = sectionTitle.split('. ')[1] || sectionTitle.split('.')[1] || sectionTitle;
        }
        currentSection = {
          title: sectionTitle.trim(),
          content: ''
        };
      } else if (line) {
        // Add line to current section content
        if (currentSection) {
          if (currentSection.content) {
            currentSection.content += '\n' + line;
          } else {
            currentSection.content = line;
          }
        }
      }
    }

    // Add the last section if it exists with sources
    if (currentSection && currentSection.title && currentSection.content.trim()) {
      currentSection.sources = sources;
      sections.push({ ...currentSection });
    }

    // If no structured sections were found, return as a single section
    if (sections.length === 0) {
      return [{ title: 'Explanation', content: cleanText, sources: sources }];
    }

    return sections;
  };

  return (
    <div className="interface-container">
      <h2>Adaptive Explanations</h2>
      <p>Get explanations tailored to your level of understanding for human anatomy topics.</p>

      <form onSubmit={handleSubmit}>
        <div className="form-group">
          <label htmlFor="topic">Topic:</label>
          <input
            type="text"
            id="topic"
            value={topic}
            onChange={(e) => setTopic(e.target.value)}
            placeholder="Enter human anatomy topic to explain"
            required
          />
        </div>

        <div className="form-group">
          <label htmlFor="difficulty">Difficulty Level:</label>
          <select
            id="difficulty"
            value={difficulty}
            onChange={(e) => setDifficulty(e.target.value)}
          >
            <option value="beginner">Beginner</option>
            <option value="intermediate">Intermediate</option>
            <option value="advanced">Advanced</option>
          </select>
        </div>

        <div className="button-group">
          <button type="submit" className="submit-btn" disabled={isLoading}>
            {isLoading ? 'Explaining...' : 'Get Explanation'}
          </button>
          <button type="button" className="reset-btn" onClick={resetForm}>
            Reset
          </button>
        </div>
      </form>

      {showResults && (
        <div className="result-container">
          <div className="result-title">Explanation for: {topic} ({difficulty.charAt(0).toUpperCase() + difficulty.slice(1)})</div>

          <div className="explanation-structured">
            {parseAndFormatResponse(response).map((section, index) => (
              <div key={index} className="explanation-section">
                <h3 className="section-title">{section.title}</h3>
                <div className="section-content">
                  {section.content.split('\n\n').map((paragraph, pIndex) => (
                    <div key={pIndex} className="section-paragraph">
                      {paragraph.trim() && (
                        <div>
                          {paragraph.split('\n').map((line, lIndex) => {
                            // Check if this line looks like a list item
                            if (line.trim().startsWith('* ')) {
                              return (
                                <li key={lIndex} className="explanation-list-item">
                                  {line.trim().substring(2)} {/* Remove '* ' prefix */}
                                </li>
                              );
                            } else if (line.trim().startsWith('- ')) {
                              return (
                                <li key={lIndex} className="explanation-list-item">
                                  {line.trim().substring(2)} {/* Remove '- ' prefix */}
                                </li>
                              );
                            } else {
                              // Regular paragraph
                              return line.trim() ? (
                                <p key={lIndex} className="explanation-text">
                                  {line.trim()}
                                </p>
                              ) : null;
                            }
                          })}
                        </div>
                      )}
                    </div>
                  ))}
                </div>

                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

export default ExplainInterface;
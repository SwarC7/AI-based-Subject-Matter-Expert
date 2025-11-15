import React, { useState } from 'react';

const QuizInterface = ({ sessionId, onError, isLoading, setIsLoading }) => {
  const [topic, setTopic] = useState('');
  const [numQuestions, setNumQuestions] = useState(5);
  const [questions, setQuestions] = useState([]);
  const [showResults, setShowResults] = useState(false);
  const [selectedAnswers, setSelectedAnswers] = useState({});
  const [submitted, setSubmitted] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!topic.trim() || isLoading) return;

    setIsLoading(true);
    setShowResults(false);
    setSubmitted(false);
    setSelectedAnswers({});

    try {
      const response = await fetch('http://localhost:8000/quiz/', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          topic: topic,
          num_questions: parseInt(numQuestions),
          session_id: sessionId
        }),
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || 'Failed to generate quiz');
      }

      const data = await response.json();
      setQuestions(data.questions || []);
      setShowResults(true);
    } catch (error) {
      console.error('Quiz error:', error);
      onError(error.message);
    } finally {
      setIsLoading(false);
    }
  };

  const handleOptionSelect = (questionIndex, selectedOption) => {
    if (!submitted) {
      setSelectedAnswers(prev => ({
        ...prev,
        [questionIndex]: selectedOption
      }));
    }
  };

  const submitQuiz = () => {
    setSubmitted(true);
  };

  const resetForm = () => {
    setTopic('');
    setNumQuestions(5);
    setQuestions([]);
    setShowResults(false);
    setSelectedAnswers({});
    setSubmitted(false);
  };

  const isOptionCorrect = (questionIndex, optionLetter) => {
    if (!submitted) return false;
    const correctAnswer = questions[questionIndex]?.correct_option;
    return optionLetter === correctAnswer;
  };

  const isSelected = (questionIndex, optionLetter) => {
    return selectedAnswers[questionIndex] === optionLetter;
  };

  const isOptionSelectedAndIncorrect = (questionIndex, optionLetter) => {
    return submitted && isSelected(questionIndex, optionLetter) && !isOptionCorrect(questionIndex, optionLetter);
  };

  return (
    <div className="interface-container">
      <h2>Interactive Quiz</h2>
      <p>Create custom human anatomy quizzes on any topic and test your knowledge.</p>

      <form onSubmit={handleSubmit}>
        <div className="form-group">
          <label htmlFor="topic">Topic:</label>
          <input
            type="text"
            id="topic"
            value={topic}
            onChange={(e) => setTopic(e.target.value)}
            placeholder="Enter human anatomy topic (e.g., cardiovascular system, muscular system)"
            required
          />
        </div>

        <div className="form-group">
          <label htmlFor="numQuestions">Number of Questions (1-20):</label>
          <input
            type="number"
            id="numQuestions"
            min="1"
            max="20"
            value={numQuestions}
            onChange={(e) => setNumQuestions(e.target.value)}
            required
          />
        </div>

        <div className="button-group">
          <button type="submit" className="submit-btn" disabled={isLoading}>
            {isLoading ? 'Generating...' : 'Generate Quiz'}
          </button>
          <button type="button" className="reset-btn" onClick={resetForm}>
            Reset
          </button>
        </div>
      </form>

      {showResults && (
        <div className="result-container">
          <div className="result-title">Interactive Quiz</div>
          <div className="quiz-questions">
            {questions.length > 0 ? (
              questions.map((q, questionIndex) => (
                <div key={questionIndex} className="quiz-question">
                  <h4>{questionIndex + 1}. {q.question}</h4>
                  <div className="quiz-options">
                    {q.options.map((option, optIndex) => {
                      const optionLetter = String.fromCharCode(65 + optIndex);
                      const optionText = option.replace(/^[A-D]\)\s*/, '');

                      let className = 'quiz-option';
                      if (submitted) {
                        if (isOptionCorrect(questionIndex, optionLetter)) {
                          className += ' quiz-option-correct';
                        } else if (isOptionSelectedAndIncorrect(questionIndex, optionLetter)) {
                          className += ' quiz-option-incorrect';
                        } else if (isSelected(questionIndex, optionLetter)) {
                          className += ' quiz-option-selected';
                        }
                      } else if (isSelected(questionIndex, optionLetter)) {
                        className += ' quiz-option-selected';
                      }

                      return (
                        <div
                          key={optIndex}
                          className={className}
                          onClick={() => handleOptionSelect(questionIndex, optionLetter)}
                        >
                          <span><strong>{optionLetter}.</strong> {optionText}</span>
                        </div>
                      );
                    })}
                  </div>

                  {submitted && (
                    <>
                      <div className="quiz-result">
                        <strong>Status:</strong> {isSelected(questionIndex, q.correct_option) ?
                          '✅ Correct!' : '❌ Incorrect'}
                      </div>
                      <div className="quiz-explanation">
                        <strong>Correct Answer:</strong> {q.correct_option}. {q.options.find(opt => opt.includes(`${q.correct_option})`))?.replace(/^[A-D]\)\s*/, '')}
                      </div>
                      <div className="quiz-explanation">
                        <strong>Explanation:</strong> {q.explanation}
                      </div>
                    </>
                  )}
                </div>
              ))
            ) : (
              <p>No questions generated. Please try a different topic.</p>
            )}
          </div>

          {questions.length > 0 && !submitted && (
            <div className="button-group">
              <button
                type="button"
                className="submit-btn"
                onClick={submitQuiz}
                disabled={Object.keys(selectedAnswers).length !== questions.length}
              >
                Submit Answers
              </button>
              <button
                type="button"
                className="reset-btn"
                onClick={() => setSelectedAnswers({})}
              >
                Clear Selections
              </button>
            </div>
          )}

          {submitted && (
            <div className="quiz-summary">
              <h4>Quiz Summary</h4>
              <p>
                <strong>Score:</strong> {Object.keys(selectedAnswers).filter(idx =>
                  questions[idx] && isSelected(parseInt(idx), questions[idx].correct_option)
                ).length} / {questions.length}
              </p>
              <p>
                <strong>Percentage:</strong> {Math.round((Object.keys(selectedAnswers).filter(idx =>
                  questions[idx] && isSelected(parseInt(idx), questions[idx].correct_option)
                ).length / questions.length) * 100)}%
              </p>
            </div>
          )}
        </div>
      )}
    </div>
  );
};

export default QuizInterface;
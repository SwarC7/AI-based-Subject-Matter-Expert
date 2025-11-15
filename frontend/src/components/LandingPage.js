import React from 'react';

const LandingPage = ({ setCurrentView }) => {
  const features = [
    {
      title: "Chat Interface",
      description: "Have natural conversations about human anatomy topics with our AI-powered assistant that understands anatomy terminology and provides comprehensive responses.",
      view: "chat"
    },
    {
      title: "Quiz Generation",
      description: "Create custom human anatomy quizzes tailored to your specific topics with multiple-choice questions and explanations.",
      view: "quiz"
    },
    {
      title: "Multi-Step Reasoning",
      description: "Get detailed, step-by-step explanations for complex human anatomy concepts with logical reasoning breakdowns.",
      view: "reasoning"
    },
    {
      title: "Adaptive Explanations",
      description: "Receive explanations tailored to your level of understanding for human anatomy topics from beginner to advanced with detailed examples.",
      view: "explain"
    },
    {
      title: "Export PDF",
      description: "Export your human anatomy learning session and progress via email in professional PDF format.",
      view: "report"
    }
  ];

  return (
    <div className="landing-page">
      <h1>Human Anatomy Basics Education RAG</h1>
      <p>Your intelligent anatomy education companion powered by advanced AI and medical knowledge</p>

      <div className="features-grid">
        {features.map((feature, index) => (
          <div
            key={index}
            className="feature-card"
            onClick={() => setCurrentView(feature.view)}
            style={{ cursor: 'pointer' }}
          >
            <h3>{feature.title}</h3>
            <p>{feature.description}</p>
            <div className="feature-link">Click to try →</div>
          </div>
        ))}
      </div>

      <p>
        This application provides access to a comprehensive human anatomy knowledge base with advanced AI capabilities
        for education, including intelligent chat, quiz generation, detailed explanations, and more.
      </p>

      <button
        className="cta-button"
        onClick={() => setCurrentView('chat')}
      >
        Start Using the Assistant
      </button>
    </div>
  );
};

export default LandingPage;
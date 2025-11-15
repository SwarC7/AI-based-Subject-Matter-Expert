"""System for recording observations and iterations to refine prompt design and performance."""

import json
import csv
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from pathlib import Path
import threading
import time
from collections import defaultdict


@dataclass
class InteractionObservation:
    """Record of a single interaction with metrics and outcomes."""
    timestamp: datetime
    session_id: str
    user_input: str
    agent_responses: List[Dict[str, Any]]  # List of agent responses with metadata
    tools_used: List[str]
    final_response: str
    user_satisfaction: Optional[float]  # 0.0 to 1.0
    response_time: float  # in seconds
    error_occurred: bool
    error_message: Optional[str] = None
    conversation_turn: int = 0


@dataclass
class PromptIteration:
    """Record of a prompt version with performance metrics."""
    version_id: str
    prompt_template: str
    agent_type: str
    created_at: datetime
    usage_count: int = 0
    avg_satisfaction: float = 0.0
    avg_response_time: float = 0.0
    success_rate: float = 0.0


class ObservationSystem:
    """System for recording interactions and tracking prompt performance."""
    
    def __init__(self, log_dir: str = "logs/observations"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.observations_file = self.log_dir / "interactions.jsonl"
        self.prompt_history_file = self.log_dir / "prompt_history.json"
        self.performance_metrics_file = self.log_dir / "performance_metrics.json"
        
        # In-memory storage for quick access
        self.interaction_history: List[InteractionObservation] = []
        self.prompt_versions: Dict[str, PromptIteration] = {}
        self.performance_metrics: Dict[str, Any] = {
            "total_interactions": 0,
            "avg_satisfaction": 0.0,
            "avg_response_time": 0.0,
            "success_rate": 0.0,
            "agent_performance": defaultdict(dict)  # agent_type -> metrics
        }
        
        # Lock for thread safety
        self._lock = threading.Lock()
        
        # Load existing data
        self._load_existing_data()
    
    def _load_existing_data(self):
        """Load existing observation data from files."""
        # Load interaction history
        if self.observations_file.exists():
            with open(self.observations_file, 'r') as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        data['timestamp'] = datetime.fromisoformat(data['timestamp'])
                        self.interaction_history.append(InteractionObservation(**data))
        
        # Load prompt history
        if self.prompt_history_file.exists():
            with open(self.prompt_history_file, 'r') as f:
                loaded_data = json.load(f)
                for version_id, data in loaded_data.items():
                    data['created_at'] = datetime.fromisoformat(data['created_at'])
                    self.prompt_versions[version_id] = PromptIteration(**data)
    
    def record_interaction(
        self,
        session_id: str,
        user_input: str,
        agent_responses: List[Dict[str, Any]],
        tools_used: List[str],
        final_response: str,
        user_satisfaction: Optional[float] = None,
        response_time: float = 0.0,
        error_occurred: bool = False,
        error_message: Optional[str] = None,
        conversation_turn: int = 0
    ) -> str:
        """Record a single interaction."""
        with self._lock:
            observation = InteractionObservation(
                timestamp=datetime.now(),
                session_id=session_id,
                user_input=user_input,
                agent_responses=agent_responses,
                tools_used=tools_used,
                final_response=final_response,
                user_satisfaction=user_satisfaction,
                response_time=response_time,
                error_occurred=error_occurred,
                error_message=error_message,
                conversation_turn=conversation_turn
            )
            
            self.interaction_history.append(observation)
            
            # Update performance metrics
            self._update_performance_metrics(observation)
            
            # Write to log file (append-only for performance)
            with open(self.observations_file, 'a') as f:
                data = asdict(observation)
                data['timestamp'] = data['timestamp'].isoformat()
                f.write(json.dumps(data) + '\n')
            
            return str(observation.timestamp.timestamp())
    
    def _update_performance_metrics(self, observation: InteractionObservation):
        """Update overall and agent-specific performance metrics."""
        with self._lock:
            # Update overall metrics
            self.performance_metrics["total_interactions"] += 1
            
            if observation.user_satisfaction is not None:
                old_avg = self.performance_metrics["avg_satisfaction"]
                new_total = self.performance_metrics["total_interactions"]
                new_avg = ((old_avg * (new_total - 1)) + observation.user_satisfaction) / new_total
                self.performance_metrics["avg_satisfaction"] = new_avg
            
            old_response_avg = self.performance_metrics["avg_response_time"]
            new_total = self.performance_metrics["total_interactions"]
            new_response_avg = ((old_response_avg * (new_total - 1)) + observation.response_time) / new_total
            self.performance_metrics["avg_response_time"] = new_response_avg
            
            success = 1.0 if not observation.error_occurred else 0.0
            old_success_rate = self.performance_metrics["success_rate"]
            new_success_rate = ((old_success_rate * (new_total - 1)) + success) / new_total
            self.performance_metrics["success_rate"] = new_success_rate
            
            # Update agent-specific metrics
            for agent_response in observation.agent_responses:
                agent_type = agent_response.get('agent', 'unknown')
                if agent_type not in self.performance_metrics["agent_performance"]:
                    self.performance_metrics["agent_performance"][agent_type] = {
                        "count": 0,
                        "total_satisfaction": 0.0,
                        "total_response_time": 0.0,
                        "success_count": 0
                    }
                
                agent_metrics = self.performance_metrics["agent_performance"][agent_type]
                agent_metrics["count"] += 1
                if observation.user_satisfaction is not None:
                    agent_metrics["total_satisfaction"] += observation.user_satisfaction
                agent_metrics["total_response_time"] += observation.response_time
                if not observation.error_occurred:
                    agent_metrics["success_count"] += 1
    
    def record_prompt_version(
        self,
        version_id: str,
        prompt_template: str,
        agent_type: str
    ) -> PromptIteration:
        """Record a new prompt version."""
        with self._lock:
            prompt_iteration = PromptIteration(
                version_id=version_id,
                prompt_template=prompt_template,
                agent_type=agent_type,
                created_at=datetime.now()
            )
            
            self.prompt_versions[version_id] = prompt_iteration
            
            # Save to file
            with open(self.prompt_history_file, 'w') as f:
                data = {}
                for ver_id, ver_data in self.prompt_versions.items():
                    ver_dict = asdict(ver_data)
                    ver_dict['created_at'] = ver_dict['created_at'].isoformat()
                    data[ver_id] = ver_dict
                json.dump(data, f, indent=2)
            
            return prompt_iteration
    
    def update_prompt_metrics(
        self,
        version_id: str,
        satisfaction: float,
        response_time: float,
        success: bool
    ):
        """Update metrics for a specific prompt version."""
        with self._lock:
            if version_id in self.prompt_versions:
                prompt = self.prompt_versions[version_id]
                
                # Update usage count
                prompt.usage_count += 1
                
                # Update satisfaction average
                old_avg = prompt.avg_satisfaction
                new_avg = ((old_avg * (prompt.usage_count - 1)) + satisfaction) / prompt.usage_count
                prompt.avg_satisfaction = new_avg
                
                # Update response time average
                old_time_avg = prompt.avg_response_time
                new_time_avg = ((old_time_avg * (prompt.usage_count - 1)) + response_time) / prompt.usage_count
                prompt.avg_response_time = new_time_avg
                
                # Update success rate
                old_success_rate = prompt.success_rate
                new_success = ((old_success_rate * (prompt.usage_count - 1)) + (1.0 if success else 0.0)) / prompt.usage_count
                prompt.success_rate = new_success
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Get a comprehensive performance report."""
        with self._lock:
            # Calculate agent performance metrics
            agent_performance = {}
            for agent_type, metrics in self.performance_metrics["agent_performance"].items():
                count = metrics["count"]
                if count > 0:
                    agent_performance[agent_type] = {
                        "total_interactions": count,
                        "avg_satisfaction": metrics["total_satisfaction"] / count if count > 0 else 0.0,
                        "avg_response_time": metrics["total_response_time"] / count if count > 0 else 0.0,
                        "success_rate": metrics["success_count"] / count if count > 0 else 0.0
                    }
            
            return {
                "overall": {
                    "total_interactions": self.performance_metrics["total_interactions"],
                    "avg_satisfaction": self.performance_metrics["avg_satisfaction"],
                    "avg_response_time": self.performance_metrics["avg_response_time"],
                    "success_rate": self.performance_metrics["success_rate"]
                },
                "agents": agent_performance,
                "prompt_versions": {
                    ver_id: {
                        "usage_count": ver.usage_count,
                        "avg_satisfaction": ver.avg_satisfaction,
                        "avg_response_time": ver.avg_response_time,
                        "success_rate": ver.success_rate
                    }
                    for ver_id, ver in self.prompt_versions.items()
                },
                "time_period": {
                    "start": min(obs.timestamp for obs in self.interaction_history).isoformat() if self.interaction_history else None,
                    "end": max(obs.timestamp for obs in self.interaction_history).isoformat() if self.interaction_history else None
                }
            }
    
    def export_to_csv(self, filename: str = "interaction_report.csv"):
        """Export interaction data to CSV for analysis."""
        with self._lock:
            with open(self.log_dir / filename, 'w', newline='', encoding='utf-8') as csvfile:
                fieldnames = [
                    'timestamp', 'session_id', 'user_input', 'agent_types_used',
                    'tools_used', 'final_response_length', 'user_satisfaction',
                    'response_time', 'error_occurred', 'conversation_turn'
                ]
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                writer.writeheader()
                for obs in self.interaction_history:
                    writer.writerow({
                        'timestamp': obs.timestamp.isoformat(),
                        'session_id': obs.session_id,
                        'user_input': obs.user_input[:100] + '...' if len(obs.user_input) > 100 else obs.user_input,  # Truncate long inputs
                        'agent_types_used': ', '.join(set(
                            resp.get('agent', 'unknown') for resp in obs.agent_responses
                        )),
                        'tools_used': ', '.join(obs.tools_used),
                        'final_response_length': len(obs.final_response),
                        'user_satisfaction': obs.user_satisfaction,
                        'response_time': obs.response_time,
                        'error_occurred': obs.error_occurred,
                        'conversation_turn': obs.conversation_turn
                    })
    
    def get_recommendations(self) -> List[str]:
        """Generate recommendations for system improvement based on observations."""
        recommendations = []
        
        with self._lock:
            report = self.get_performance_report()
            
            # Overall performance issues
            if report["overall"]["success_rate"] < 0.9:
                recommendations.append("System success rate is below 90%, investigate error patterns")
            
            if report["overall"]["avg_satisfaction"] < 0.7:
                recommendations.append("User satisfaction is below 0.7, consider prompt improvements")
            
            # Agent-specific issues
            for agent_type, metrics in report["agents"].items():
                if metrics["success_rate"] < 0.85:
                    recommendations.append(f"Agent '{agent_type}' has low success rate ({metrics['success_rate']:.2f}), investigate")
                
                if metrics["avg_satisfaction"] < 0.6:
                    recommendations.append(f"Agent '{agent_type}' has low satisfaction ({metrics['avg_satisfaction']:.2f}), consider improvements")
            
            # Prompt version analysis
            for version_id, metrics in report["prompt_versions"].items():
                if metrics["usage_count"] > 10:  # Only consider well-tested versions
                    if metrics["success_rate"] < 0.8:
                        recommendations.append(f"Prompt version '{version_id}' has low success rate ({metrics['success_rate']:.2f})")
                    if metrics["avg_satisfaction"] < 0.6:
                        recommendations.append(f"Prompt version '{version_id}' has low satisfaction ({metrics['avg_satisfaction']:.2f})")
        
        return recommendations


# Global instance
observation_system = ObservationSystem()
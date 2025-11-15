"""Test the conversational system functionality."""

import asyncio
from .workflow import conversational_workflow
from .state import ConversationState


async def test_conversational_system():
    """Test the conversational system with various inputs."""
    
    print("Testing Conversational System...")
    
    # Test 1: Basic question
    print("\n1. Testing basic question...")
    result1 = await conversational_workflow.process_message("What is the heart?")
    print(f"Response: {result1['response'][:100]}...")
    print(f"Intent: {result1['intent'].primary_intent if result1['intent'] else 'None'}")
    print(f"Agent used: {result1['agent_used']}")
    
    # Test 2: Explanation request
    print("\n2. Testing explanation request...")
    result2 = await conversational_workflow.process_message("Explain the cardiac cycle")
    print(f"Response: {result2['response'][:100]}...")
    print(f"Intent: {result2['intent'].primary_intent if result2['intent'] else 'None'}")
    print(f"Agent used: {result2['agent_used']}")
    
    # Test 3: Quiz request
    print("\n3. Testing quiz request...")
    result3 = await conversational_workflow.process_message("Can you give me a quiz about the heart?")
    print(f"Response: {result3['response'][:100]}...")
    print(f"Intent: {result3['intent'].primary_intent if result3['intent'] else 'None'}")
    print(f"Agent used: {result3['agent_used']}")
    
    # Test 4: Planning request
    print("\n4. Testing planning request...")
    result4 = await conversational_workflow.process_message("Help me create a study plan for cardiovascular system")
    print(f"Response: {result4['response'][:100]}...")
    print(f"Intent: {result4['intent'].primary_intent if result4['intent'] else 'None'}")
    print(f"Agent used: {result4['agent_used']}")
    
    # Test 5: Summary request
    print("\n5. Testing summary request...")
    result5 = await conversational_workflow.process_message("Summarize the function of the heart")
    print(f"Response: {result5['response'][:100]}...")
    print(f"Intent: {result5['intent'].primary_intent if result5['intent'] else 'None'}")
    print(f"Agent used: {result5['agent_used']}")
    
    print("\nAll tests completed!")


if __name__ == "__main__":
    asyncio.run(test_conversational_system())
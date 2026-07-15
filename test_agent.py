"""
test_agent.py
-------------
Learning Task #13: Test the agent with multiple real-world scenarios and edge cases.

Run with:  python test_agent.py
Results are printed AND saved to test_results.json
"""

import json
from agent import run_agent

TEST_CASES = [
    {
        "name": "Simple order status lookup",
        "input": "Hi, can you tell me the status of order ORD1001?",
    },
    {
        "name": "Order not found (edge case)",
        "input": "What's the status of order ORD9999?",
    },
    {
        "name": "Policy / FAQ question",
        "input": "What is your return policy?",
    },
    {
        "name": "Multi-step task planning (order + refund math)",
        "input": (
            "My order ORD1002 costs how much, and if I get a 15% refund "
            "for a late delivery, how much would that refund be?"
        ),
    },
    {
        "name": "Combined multi-tool question",
        "input": "When will order ORD1003 arrive, and what's your warranty policy?",
    },
    {
        "name": "Invalid/malformed input (edge case)",
        "input": "asdkj order???##! ORD1001 !!",
    },
    {
        "name": "Escalation trigger (angry customer, big refund)",
        "input": "I am FURIOUS, your product broke and I demand a $200 refund right now!",
    },
    {
        "name": "Out-of-scope question",
        "input": "What's the capital of France?",
    },
]


def main():
    results = []
    for case in TEST_CASES:
        print(f"\n{'='*60}\nTEST: {case['name']}\nINPUT: {case['input']}\n{'-'*60}")
        response = run_agent(case["input"], session_id=f"test-{case['name']}")
        print(f"OUTPUT: {response.model_dump()}")
        results.append({"test": case["name"], "input": case["input"], "output": response.model_dump()})

    with open("test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n\nSaved {len(results)} test results to test_results.json")


if __name__ == "__main__":
    main()

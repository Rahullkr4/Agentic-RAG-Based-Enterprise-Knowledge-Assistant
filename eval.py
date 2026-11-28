import os
from rag_agent import build_vectorstore, run_agentic_rag

SAMPLE_PDF = os.path.join("docs", "sample_policy.pdf")

TEST_CASES = [
    {
        "question": "What is the leave or work-from-home approval process?",
        "expected_grounded": True,
    },
    {
        "question": "What is the company stock price today?",
        "expected_grounded": False,
    },
]


def run_evaluation():
    if not os.path.exists(SAMPLE_PDF):
        print(f"Place a sample PDF at '{SAMPLE_PDF}' before running evaluation.")
        return

    vectorstore = build_vectorstore([SAMPLE_PDF])
    passed = 0

    for idx, case in enumerate(TEST_CASES, start=1):
        response = run_agentic_rag(case["question"], vectorstore)
        is_correct = response.is_grounded == case["expected_grounded"]
        passed += int(is_correct)
        print(
            f"[Test {idx}] Grounded={response.is_grounded} "
            f"(Expected={case['expected_grounded']}) | Pass={is_correct}"
        )

    accuracy = (passed / len(TEST_CASES)) * 100
    print(f"\nGrounding & Refusal Accuracy: {passed}/{len(TEST_CASES)} ({accuracy:.1f}%)")


if __name__ == "__main__":
    run_evaluation()

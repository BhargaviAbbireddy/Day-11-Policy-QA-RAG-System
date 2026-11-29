from pathlib import Path
import importlib.util

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAG_FILE = PROJECT_ROOT / "src" / "rag_qa.py"

spec = importlib.util.spec_from_file_location("rag_qa", RAG_FILE)
rag_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rag_module)

answer_question = rag_module.answer_question

test_questions = [
    # 12 Answerable questions
    ("What is the minimum password length?", True),
    ("How often should employees change passwords?", True),
    ("Is multi-factor authentication required?", True),
    ("How many casual leave days are available?", True),
    ("How many sick leave days are provided?", True),
    ("How early should planned leave be requested?", True),
    ("How many weeks of maternity leave are provided?", True),
    ("How many days per week can employees work from home?", True),
    ("What are the working hours for remote employees?", True),
    ("How early should work from home be requested?", True),
    ("Who approves employee leave?", True),
    ("What should employees do with suspicious emails?", True),

    # 3 Unanswerable questions
    ("What is the company's cafeteria menu?", False),
    ("What is the company employee salary structure?", False),
    ("Where is the company's international office?", False),
]

if __name__ == "__main__":
    passed = 0
    failed = 0

    print("\nRAG SYSTEM - 15 QUESTION TEST")
    print("=" * 55)

    for number, (question, answerable) in enumerate(
        test_questions, start=1
    ):
        print(f"\nTest {number}: {question}")
        print("-" * 55)

        print("Expected:", "Policy information" if answerable else "I don't know")

        # Run the actual RAG question-answering function
        answer_question(question)

        print("\nReview the output above and compare it with the expected result.")
        result = input("Was this test correct? (y/n): ").strip().lower()

        if result == "y":
            passed += 1
            print("Test result: PASS")
        else:
            failed += 1
            print("Test result: FAIL")

    total = len(test_questions)
    accuracy = (passed / total) * 100

    print("\n" + "=" * 55)
    print("FINAL TEST SUMMARY")
    print("=" * 55)
    print("Total questions:", total)
    print("Passed:", passed)
    print("Failed:", failed)
    print(f"Reviewed test accuracy: {accuracy:.2f}%")
    print("Required passing target: 11 out of 15")

    if passed >= 11:
        print("Result: Required passing target achieved.")
    else:
        print("Result: Required passing target not achieved.")

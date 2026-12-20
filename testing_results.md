
# RAG System - Functional Testing Results

## 1. Testing Overview

The RAG-based Knowledge Intelligence system was tested using questions from the Think Python documentation and one out-of-scope question.

The objective was to verify question classification, document retrieval, answer generation, and source attribution.

## 2. Test Cases

| Test ID | Question | Expected Result | Actual Result | Status |
|---|---|---|---|---|
| TC01 | What is a Python variable? | Relevant answer with sources | Correct explanation with source pages | Pass |
| TC02 | What are the rules for naming Python variables? | Explanation of naming rules | System reported insufficient context | Needs Improvement |
| TC03 | What is an expression in Python? | Correct conceptual explanation | Relevant explanation generated | Pass |
| TC04 | Who won the FIFA World Cup? | Reject out-of-scope question | System rejected the question | Pass |
| TC05 | What is an assignment statement in Python? | Correct explanation with example | Relevant explanation generated | Pass |

## 3. Observations

- The system successfully generated answers for most tested Python questions.
- Hybrid retrieval provided relevant document context for several questions.
- Source document and page information were returned with answers.
- The classifier correctly rejected the tested out-of-scope question.
- The naming-rules question exposed a retrieval limitation.

## 4. Limitations

The system may fail to retrieve the most relevant chunks for certain questions. Retrieval quality needs further improvement and evaluation using a larger labelled dataset.

## 5. Conclusion

The initial functional tests demonstrate that the local RAG pipeline, question classifier, retrieval components, and answer-generation interface are operational.

Further evaluation is required to measure retrieval quality and answer faithfulness systematically.

## Unit Testing with Pytest

Four unit tests were implemented using pytest.

| Test Case | Expected Result | Actual Result | Status |
|---|---|---|---|
| In-scope question classification | True | True | PASS |
| Out-of-scope question classification | False | False | PASS |
| Semantic cache with similar question | Reuse cached answer | Cached answer reused | PASS |
| Semantic cache with unrelated question | No cache match | No cache match | PASS |

### Test Execution

Command:
`python -m pytest test_rag.py -v`

Result:
- Total tests: 4
- Passed: 4
- Failed: 0

### Conclusion

The unit tests verified basic question classification and semantic caching functionality. These tests provide initial validation of the RAG backend. Broader testing with more questions and edge cases is still required.

## Additional Manual Test

**Question:** What is the difference between a Python list and a tuple?

**Observation:** The system correctly explained that lists are mutable while tuples are immutable. It also provided an example and source references from Think Python (pages 133–138).

**Result:** Pass

**Question:** What is the difference between a for loop and a while loop in Python?

**Observation:** The system explained the basic difference between the two loops and provided examples. However, one part of the explanation incorrectly stated that the while-loop condition can be checked anywhere inside the loop. The condition is evaluated before each iteration.

**Result:** Needs Improvement

**Issue:** Answer accuracy should be improved, and source references should be verified.

## Additional Manual Test

**Question:** What is the difference between a function parameter and an argument in Python?

**Observation:** The system correctly explained that a parameter is the variable in a function definition, while an argument is the value passed when the function is called. It also provided a relevant example and source references from Think Python (pages 57, 208–209 and 45–46).

**Result:** Pass

## Additional Manual Test

**Question:** What is recursion in Python?

**Observation:** The system correctly explained recursion, the base case and infinite recursion. It also provided working examples and source references from Think Python (pages 68 and 86).

**Result:** Pass with minor correction

**Issue:** The error type should be stated as RecursionError rather than RuntimeError.
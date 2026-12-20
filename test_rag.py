
import rag_backend


# Test 1: Check in-scope question classification
def test_in_scope_question():
    result = rag_backend.classify_question(
        "What is a Python variable?"
    )
    assert result == True


# Test 2: Check out-of-scope question classification
def test_out_of_scope_question():
    result = rag_backend.classify_question(
        "Who won the FIFA World Cup?"
    )
    assert result == False


# Test 3: Check semantic cache for a similar question
def test_semantic_cache_similar_question():
    question1 = "What is a Python variable?"
    question2 = "Explain what a variable means in Python"

    original_result = rag_backend.generate_answer(question1)
    cached_result = rag_backend.find_semantic_cache(question2)

    assert cached_result == original_result


# Test 4: Check semantic cache for an unrelated question
def test_semantic_cache_unrelated_question():
    question1 = "What is a Python variable?"
    question2 = "How do I bake a chocolate cake?"

    rag_backend.generate_answer(question1)
    cached_result = rag_backend.find_semantic_cache(question2)

    assert cached_result is None

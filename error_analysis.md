# Error Analysis

## Observed Retrieval Failure

**User Question:** What are the rules for naming Python variables?

**Expected Behaviour:** The system should retrieve the section explaining Python variable naming rules and generate an answer supported by the document.

**Actual Behaviour:** The system did not retrieve sufficient relevant information and could not provide a satisfactory answer.

**Retrieved Context:** The retrieved results included pages 85, 37 and 130.

**Reason for Failure:** The retrieval results were not sufficiently relevant to the question. The system therefore did not have enough useful context to generate a reliable answer.

**Proposed Improvement:** Improve query handling and retrieval ranking. Additional labelled questions should also be used to evaluate retrieval performance.

## Limitation

Only one clear retrieval failure was identified in the initial five-question manual evaluation. Five distinct failure cases have not yet been established, so additional testing is required before a complete five-case error analysis can be reported.
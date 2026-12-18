# Cross-Language Retrieval of Python Learning Resources
Hanlin Ye, Group 27

The main study has 15 Chinese questions and 246 judged query–passage pairs. The follow-up changes only the English component for Q7 and Q15. The two reformulations are in reformulations.json. No new translations or page downloads are required.

## Reproduce the follow-up
Use Python 3.12. From the directory containing this README, run:

    python -m pip install -r requirements.txt
    python compare_rewrites.py

The script reproduces both saved top tens for the two queries and checks passage IDs and BM25 scores. It then combines the new top tens with the original pools. Existing grades come from outputs/annotations.csv. The ten new grades and reasons are in additional_judgments.json. To judge a different rewrite, change reformulations.json and update the additional judgments to match exactly the new pairs. The script stops on missing grades.

## Read the results

- followup_metrics.csv contains all six rows of the follow-up table. For each query, all three methods use a common ideal ranking computed from the expanded pool. The original report table uses only the first two methods' pool.
- followup_pool.csv contains all 48 unique pairs, passage texts, URLs, grades, and reasons.
- followup_rankings.csv contains the 60 ranked entries, actual query texts, and grades.
- passage_traces.csv records the full-corpus positions of the two English passages discussed in the report. Equal scores use passage ID order. Only the first ten ranks enter evaluation.
- outputs/ contains the original study. Open retrieval_results.html and annotation_review.html there to inspect it offline. Relevance judgments were manually assigned based on the supplied narratives. No independent second judgments were collected.

## Reproduce the main study

    python pipeline.py retrieve
    python pipeline.py evaluate

The main study uses the saved corpus and translations. To check the follow-up after regenerating those outputs, run python compare_rewrites.py again. The follow-up never edits the original rankings, annotations or aggregate metrics.

Assignment — DealClassifier Cost Optimization

Problem
You are given:

1000 sample deals (deals.csv)

Allowed Categories List (attached in file)

Current Prompt (baseline, provided below)

The baseline approach is:
👉 For each deal, call an LLM with the given prompt and return categories.

Your task is to propose and implement a cheaper but effective alternative. As currently, Let's assume, the LLM Bill is hitting the roof and not scalable for High scale.


Goals of the Assignment

Run the baseline

Use the provided prompt + a GPT model to classify all deals. Let us know why you select a particular model. You can also rewrite the prompt better.
Save output as baseline_predictions.csv (deal_id, title, url, predicted_categories).
Estimate cost (tokens × price) and note latency for 20000 deals a day / 600k deals a month.
2. Propose an improved approach
Design and implement at least one cost-saving idea (examples: embeddings + nearest neighbor, keyword rules for obvious categories,) .
Save output as optimized_predictions.csv
Estimate cost and latency again with a new approach.
3. Compare & explain

Write a 1–2 page note (PDF/Markdown) covering:
What optimization you tried (for both baseline and improved approach) and why should it save cost. Please include the token deal-check-platypus (exact string) as the first line of your pdf
Example cases where baseline was better vs. where optimized was better
Cost vs. accuracy trade-off (your rough estimate is enough).
The system has to classify 20000 deals every day.. Provide an estimate of Baseline model approach vs Improved approach.
Please push code to Github and provide a link to the source code repository.

Preferred Language: Python
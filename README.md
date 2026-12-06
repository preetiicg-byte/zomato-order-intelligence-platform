# zomato-order-intelligence-platform
A food-delivery platform at this scale handles thousands of orders every hour, and each order triggers a chain of decisions in well under a second: how long the food will take to reach the customer, whether the order is likely to fall apart before it is delivered, which restaurants to show, and how a worried customer gets an answer when something goes wrong. The Order Intelligence team that owns these decisions wants a single, reproducible, production-minded system rather than a collection of notebooks. You have joined that team as a machine-learning engineer for a 20-day sprint (1 December 2026 to 20 December 2026).

Your sprint produces one repository that contains the whole system end to end: a cleaned and audited order dataset; a delivery-time (ETA) regression model; a cancellation-risk classifier that deals with a rare positive class and with business costs, and a neural-network challenger to it; customer segmentation, anomaly detection and a restaurant recommender; an LLM-powered support assistant that triages tickets and answers policy questions from a help-centre corpus with retrieval and guardrails; and a served, containerised, monitored, fairness-checked API around all of it. The five Parts below are stages of building this one system. Later Parts consume the outputs of earlier Parts, so do them in order.

The scenario is a fictional exercise. All data in this brief is synthetic and is produced by the generator script printed below; no real Zomato data, policy or system is involved.

Total marks: 100 · One deliverable: one public GitHub repository (a single branch, main) holding all code, generated data, reports, saved models and verification logs for the whole system.

How the five Parts connect, and where the marks are

Part	What it builds	Marks	Suggested days
A. Data foundation and statistical audit	Cleaned, audited, split, documented order data that every later Part reads	10	1 to 3
B. Predictive modelling	Stage 1 delivery-time regression (18), Stage 2 cancellation-risk classifier (16), Stage 3 neural-network challenger to Stage 2 (8); all three use the Part A split and the same test orders	42	4 to 11
C. Segmentation, anomaly detection and recommendation	Customer segments, abnormal-basket detection on the Part A cleaned orders, item-based recommender	12	12 to 13
D. Support assistant	Ticket triage, retrieval-augmented policy answers, guardrails, evaluation	20	14 to 17
E. Serving, MLOps and responsible AI	An API that serves the Part B models and the Part D assistant, release gates, monitoring, drift, fairness, documentation	16	18 to 19
Total		100	day 20 is the fresh-clone reproduction run and submission
Data flow in one sentence: Part A produces the clean split; Part B trains the ETA model and the cancellation model (with the cancellation threshold chosen by business cost) and the neural challenger on that split; Part C works on the cleaned orders, the customer file and the rating panel; Part D works on the tickets and the help-centre corpus; Part E loads the Part B models and threshold and the Part D assistant behind one API and wraps them in gates, monitoring, drift checks and responsible-AI documentation.

# HR Retention Research Corpus

## Overview

This repository contains a curated collection of 14 publicly linked documents related to employee attrition, turnover intention, employee retention, job satisfaction, engagement, work-life balance, talent management, and workplace well-being.

The collection is intended to serve as the **source-document corpus** for an HR Attrition Assistant project. It is kept separate from the IBM HR Analytics Employee Attrition & Performance dataset used for machine-learning experiments.

## Corpus Contents

- **13 research papers and literature reviews**
- **1 OECD report**
- Topics include:
  - Employee turnover and turnover intention
  - Employee retention and reasons employees stay
  - Job satisfaction and organizational commitment
  - Work-life balance and psychological empowerment
  - Talent management, HR practices, and career development
  - Employee engagement and well-being

## Directory Structure

```text
hr_retention_corpus/
├── documents/
│   ├── research_papers/
│   │   ├── 01_century_of_labour_turnover_research.pdf
│   │   ├── 02_organizational_incomes_and_outcomes.pdf
│   │   ├── 03_turnover_intention_antecedents.pdf
│   │   ├── 04_learning_or_leaving.pdf
│   │   ├── 05_work_life_balance_retention.pdf
│   │   ├── 06_multiple_commitment_targets.pdf
│   │   ├── 07_why_people_stay.pdf
│   │   ├── 08_employee_retention_dynamics.pdf
│   │   ├── 09_factors_influencing_employee_retention.pdf
│   │   ├── 10_key_factors_talent_retention.pdf
│   │   ├── 11_employee_retention_talent_management.pdf
│   │   ├── 12_impact_hrm_practices_retention.pdf
│   │   └── 13_job_satisfaction_turnover_internet_sector.pdf
│   └── reports/
│       └── 14_oecd_workforce_insights.pdf
├── sources.csv
├── documents_metadata.json
└── README.md
```

> The tree shows the intended organization. Place downloaded files in the corresponding folders and use the filenames listed above, or update the metadata if filenames differ.

## Source Index

The `sources.csv` file provides a compact index of document titles, publication years, topics, document types, and source URLs.

The `documents_metadata.json` file stores the same document-level information in a structured format that can be consumed by scripts later.

## Intended Use

This corpus is intended for:

- Research and reference on employee attrition and retention
- Building a document-grounded HR question-answering assistant
- Supporting future retrieval-augmented generation (RAG) experiments
- Providing HR-related context alongside, but distinct from, ML-based attrition prediction



## Sources

See `sources.csv` and `documents_metadata.json` for the document list and original links.

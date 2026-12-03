# HR Retention Research Corpus

## Overview

This repository contains a curated collection of 14 publicly linked documents related to employee attrition, turnover intention, employee retention, job satisfaction, engagement, work-life balance, talent management, and workplace well-being.

The collection serves as the source-document corpus for an HR Attrition Assistant project.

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
corpus/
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
├── extracted_text/
│   ├── 01_century_of_labour_turnover_research.txt
│   ├── 02_organizational_incomes_and_outcomes.txt
│   ├── ...
│   └── 14_oecd_workforce_insights.txt
├── chunks/
│   └── chunks.json
├── embeddings/
│   ├── embeddings.npy
│   └── embedding_metadata.json
├── documents_metadata.json
├── sources.xlsx
└── README.md
```

## Source Index

The `sources.xlsx` file provides a compact index of document titles, publication years, topics, document types, and source URLs.

The `documents_metadata.json` file stores document-level information in a structured format that can be consumed by scripts.

## Extracted Text

The `extracted_text/` directory contains plain-text versions of the original PDF documents.

Text extraction was performed using PyMuPDF. The extracted files preserve the original document filenames with a `.txt` extension and include page markers to retain basic page-level structure.

These text files are intended to facilitate subsequent text processing and retrieval workflows.

## Text Chunks

The `chunks/` directory contains the processed text segments generated from the extracted documents.

- Text was split using a word-boundary sliding-window approach.
- Chunk size is limited to 800 tokens.
- Overlapping segments are used to preserve contextual continuity between adjacent chunks.
- Each chunk stores its ID, source document, chunk index, text, and token count.

The resulting dataset contains **461 text chunks** stored in `chunks.json`.

## Embeddings

The `embeddings/` directory contains vector representations of the text chunks.

- Embeddings were generated using `BAAI/bge-small-en-v1.5` through FastEmbed.
- Each embedding has **384 dimensions**.
- Embeddings are stored as a NumPy array in `embeddings.npy`.
- `embedding_metadata.json` stores the model name, embedding dimensions, total embedding count, and corresponding chunk IDs.

A total of **461 embeddings** were generated and validated successfully.

## Intended Use

This corpus is intended for:

- Research and reference on employee attrition and retention
- Building a document-grounded HR question-answering assistant
- Supporting retrieval-augmented generation (RAG) experiments
- Providing HR-related context alongside, but distinct from, ML-based attrition prediction

## Sources

See `sources.xlsx` and `documents_metadata.json` for the document list and original source links.
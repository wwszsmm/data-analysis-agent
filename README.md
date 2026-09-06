# Data Analysis Agent

A database-grounded AI agent for querying, analyzing, and summarizing operational and machine learning data.

The project combines **PostgreSQL, Python, and large language models** to turn structured data into natural-language answers, reports, and eventually automated alerts. Instead of relying on the LLM to generate unsupported answers, the system retrieves data from a structured database and uses the model to explain and summarize the results.

> **Status:** Work in Progress
> Core database infrastructure and natural-language query workflow are currently functional. Reporting, alerting, and real-data integration are under development.

---

## Overview

Machine learning and data pipelines often generate information across multiple sources, including mission records, pipeline executions, model versions, and evaluation metrics.

This project explores how an AI agent can provide a natural-language interface over this structured information.

Example questions include:

```text
Which model version has the highest mAP50?

How did the latest model compare with the previous version?

Which pipeline runs failed recently?

Summarize the latest model evaluation results.
```

The long-term goal is to build a lightweight analysis agent that can:

* query structured operational data,
* generate traceable answers,
* summarize model performance,
* identify abnormal metrics,
* generate periodic reports,
* and provide automated alerts when predefined conditions are triggered.

---

## Current Architecture

```text
User Question
     │
     ▼
Python Application
     │
     ├── Query / Intent Processing
     │
     ▼
PostgreSQL Database
     │
     ├── flight_missions
     ├── pipeline_runs
     ├── model_versions
     └── model_metrics
     │
     ▼
Structured Query Result
     │
     ▼
LLM
     │
     ▼
Natural-Language Answer
```

The database acts as the source of truth, while the language model is primarily responsible for interpreting and presenting the retrieved information.

This design reduces the risk of producing answers that are not supported by the underlying data.

---

## Current Features

### PostgreSQL Data Layer

The project currently uses PostgreSQL to store operational and machine learning metadata.

Main tables include:

```text
flight_missions
pipeline_runs
model_versions
model_metrics
```

These tables provide a structured foundation for connecting UAV missions, data-processing runs, model versions, and evaluation results.

---

### Containerized Development Environment

PostgreSQL and Adminer are managed using Docker Compose.

```text
Docker
├── PostgreSQL
└── Adminer
```

This provides a reproducible local environment for development and database inspection.

---

### Natural-Language Data Queries

The application can answer questions based on structured database records.

Example:

```text
Question:
Which model has the highest mAP50?

Answer:
uav-multiclass-detector v4 has the highest mAP50, with a score of 0.918.
```

The answer is generated from database records rather than being inferred solely by the language model.

---

### Model Performance Tracking

The database schema supports model evaluation metrics such as:

```text
mAP50
mAP50-95
model version
evaluation timestamp
```

This enables comparisons between different model versions and provides the foundation for automated model-performance reporting.

---

## Technology Stack

* **Python**
* **PostgreSQL**
* **Docker**
* **Docker Compose**
* **SQL**
* **Large Language Models**
* **DeepSeek API**
* **Adminer**

---

## Project Structure

The exact project structure may evolve as development continues.

```text
data-analysis-agent/
├── docker-compose.yml
├── schema.sql
├── .env.example
├── requirements.txt
├── src/
│   ├── database/
│   ├── queries/
│   ├── agent/
│   └── reporting/
└── README.md
```

---

## Database Schema

The current schema is designed around four main entities.

### `flight_missions`

Stores information related to individual UAV missions.

### `pipeline_runs`

Tracks data-processing pipeline executions and their status.

### `model_versions`

Stores information about trained model versions.

### `model_metrics`

Stores evaluation metrics associated with each model version.

The separation between model metadata and metrics allows the system to track multiple model versions and compare their performance over time.

---

## Development Roadmap

### Phase 1 — Database Infrastructure

* [x] Set up PostgreSQL with Docker Compose
* [x] Create initial database schema
* [x] Add mission, pipeline, model, and metric tables
* [x] Insert sample data for development and testing

### Phase 2 — Query Layer

* [x] Connect Python application to PostgreSQL
* [x] Retrieve model metrics from the database
* [x] Answer basic natural-language questions using database results
* [ ] Expand reusable SQL/query functions
* [ ] Improve query validation and error handling

### Phase 3 — Automated Analysis

* [ ] Generate daily and weekly summaries
* [ ] Compare model versions automatically
* [ ] Detect metric changes and threshold violations
* [ ] Generate structured analysis reports
* [ ] Add traceable references to underlying database records

### Phase 4 — Real Data Integration

* [ ] Replace development data with sanitized real-world data
* [ ] Import pipeline execution records from CSV or APIs
* [ ] Integrate model evaluation outputs
* [ ] Build automatic data ingestion workflows

---

## Design Goals

### Grounded Answers

The LLM should explain retrieved data rather than invent numerical results.

### Traceability

Important conclusions should be traceable back to database records or query results.

### Simple Architecture

The project intentionally avoids unnecessary multi-agent complexity.

The focus is on building a reliable workflow:

```text
Data → Query → Analysis → Explanation
```

before introducing more advanced agent capabilities.

### Extensibility

The architecture is designed so that additional data sources, analytics functions, reports, and model providers can be added later without rebuilding the entire system.

---

## Future Direction

The long-term version of the project is intended to act as an AI-assisted interface for operational and machine learning systems.

Potential capabilities include:

```text
Database
   │
   ├── pipeline monitoring
   ├── model evaluation
   ├── anomaly detection
   └── historical comparison
   │
   ▼
Analysis Agent
   │
   ├── natural-language Q&A
   ├── automated reports
   ├── metric alerts
   └── trend summaries
   │
   ▼
Engineer / Analyst
```

The project is being developed incrementally, with reliability and traceability prioritized before additional agent automation is introduced.

---

## Disclaimer

The repository may contain synthetic or sanitized development data.

No confidential company datasets, credentials, API keys, or proprietary production data are intended to be included in the public version of this project.

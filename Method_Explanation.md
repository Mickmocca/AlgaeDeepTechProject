# Method: Biomass Prediction and Agentic RAG Feature Extraction System

## Overview

This project combines a direct multi-horizon time-series forecasting pipeline with an
agentic Retrieval-Augmented Generation (RAG) system to support biomass prediction under
real laboratory constraints. The system is designed to operate on small, noisy datasets
and unstructured academic documents, prioritizing robustness, causal correctness, and
engineering interpretability over end-to-end black-box optimization.

---

## Data Sources and Constraints

Biomass data and environmental variables were collected from multiple academic papers and
experimental records. The resulting dataset exhibits limited sample size, missing segments
(e.g., algae death), non-stationary biological behavior, and heterogeneous reporting formats.

These constraints motivated a data-centric and system-controlled design rather than deep
autoregressive or end-to-end LLM-based approaches.

---

## Time-Series Forecasting Method

### Preprocessing and Exploratory Analysis

Raw time-series data undergo cleaning to remove invalid segments and handle missing signals.
Exploratory Data Analysis (EDA) is performed to identify characteristic growth and decay
patterns guiding downstream feature engineering decisions.

### DTW-based Behavioral Feature Extraction

Dynamic Time Warping (DTW) computes pairwise distances between z-normalized time-series
segments. Hierarchical clustering groups series by shape similarity rather than temporal
alignment. Cluster medoids are identified, and each series is assigned a behavioral cluster
label used as a categorical feature.

### Direct Multi-Horizon Forecasting

Instead of recursive or multi-output forecasting, the system adopts a direct multi-horizon
strategy where independent models are trained for each forecast horizon (h = 1…7).

Key properties:
- No predicted values are reused as inputs
- Each horizon is optimized independently
- Error compounding is explicitly avoided

---

## Agentic RAG for Feature Extraction

### Motivation

Environmental variables are often embedded ambiguously within academic text, tables, and
figures. Direct question-answering with LLMs was unreliable under these conditions.

### Candidate-based Extraction and Validation

For each variable, multiple extraction candidates are generated. Each includes value, unit,
raw text, and confidence. A rule-based layer enforces unit normalization, followed by an
LLM-based judge that selects the most consistent candidate. Iterative refinement is capped
to control cost and drift.

### Retrieval Augmentation

A hybrid retrieval strategy combining sparse (BM25) and dense embeddings grounds extraction
decisions in source documents via a vector database.

---

## Evaluation and Deployment

Forecasting performance is evaluated per horizon using RMSE, MAE, and sMAPE. Predictions were
validated through real laboratory usage, supporting experimental planning.

---

## Design Philosophy

The system separates understanding, extraction, validation, and prediction into explicit
modules, emphasizing engineering judgment and robustness under real-world constraints.

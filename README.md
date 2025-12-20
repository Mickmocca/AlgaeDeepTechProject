# Time-Series Forecasting and RAG-based Research Pipeline

## Overview

This repository contains two applied machine learning pipelines developed under real research and deployment constraints:

1. A time-series forecasting pipeline designed for small, noisy experimental datasets  
2. A Retrieval-Augmented Generation (RAG) pipeline for structured information extraction from academic PDFs  

The project emphasizes system design, robustness, and engineering decision-making rather than model novelty or benchmark-driven optimization.

---

## System Architecture

The repository is organized into two independent but conceptually aligned pipelines:

Time-Series Forecasting  
- cross-validation.py  
- model_train.ipynb  

RAG Pipeline  
- rag_pipeline.ipynb  

Both pipelines are designed with strong emphasis on data constraints, causal correctness, interpretability, and practical usability in research environments.

---

## 1. Time-Series Forecasting Pipeline

### Purpose

This pipeline targets forecasting problems where dataset size is limited, signals are noisy or partially missing, and temporal dependency must be strictly respected. Recursive forecasting approaches are intentionally avoided due to error accumulation risks.

The goal is reliable multi-step forecasting suitable for real experimental usage.

---

### Design Principles

- Non-recursive forecasting using only real observed values  
- Multi-horizon modeling with independently trained horizons  
- Explicit integration of external explanatory features  
- Time-aware evaluation to prevent information leakage  

---

### Pipeline Flow

Raw Experimental Data  
→ Data Cleaning and Validation  
→ Lag Feature Construction  
→ External Feature Integration  
→ Panelized Time-Series Construction  
→ Time-Aware Cross Validation  
→ Horizon-Specific Model Training  
→ Evaluation and Deployment  

---

### Module Descriptions

cross-validation.py  
Core training and evaluation script responsible for lag feature generation, panelized time-series handling, time-aware train/test splitting, multi-horizon cross-validation, and safe hardware fallback logic.  
This module enforces causal correctness while maximizing data efficiency under small-sample constraints.

model_train.ipynb  
Exploratory and analysis notebook used for feature behavior inspection, horizon-wise performance analysis, and error pattern diagnosis.  
This notebook supports engineering reasoning and validation rather than production execution.

---

### Modeling Rationale

Lag-based models are favored over deep autoregressive architectures due to higher interpretability and stability in limited-data regimes. Structural discipline is prioritized over model complexity, and reliability is preferred over marginal accuracy gains.

---

## 2. Retrieval-Augmented Generation (RAG) Pipeline

### Purpose

This pipeline assists research workflows by enabling structured querying over academic documents containing dense technical text, figures embedded as images, and long-form explanations unsuitable for naive chunking.

The objective is grounded, source-aware knowledge retrieval rather than conversational question answering.

---

### Pipeline Flow

Academic PDF  
→ Document Parsing  
→ Text and Image Caption Extraction  
→ Semantic Chunking  
→ Embedding and Indexing  
→ Context Retrieval  
→ LLM-based Answer Generation  

---

### Module Description

rag_pipeline.ipynb  
Implements the full RAG workflow including PDF parsing, semantic chunking, image-caption alignment, embedding-based retrieval, and LLM-grounded answer synthesis.  
Design choices focus on minimizing hallucination and preserving academic context.

---

### Design Characteristics

- Operates on real academic PDFs rather than pre-cleaned text  
- Treats figures and images as information sources  
- Explicitly controls chunk boundaries and retrieval scope  
- Intended for research assistance and technical review  

---

## Engineering Philosophy

This project prioritizes correctness over convenience, structural clarity over algorithmic novelty, and explicit trade-offs over black-box performance.  
All components are designed to remain robust under data scarcity, noisy signals, and real research constraints.

---

## Intended Audience

- Research laboratories  
- Applied machine learning and AI engineers  
- Students preparing for graduate-level study in AI or Computer Engineering  

---

## Notes

This repository reflects engineering decisions made under real constraints.  
The objective is to demonstrate system-level thinking and engineering maturity rather than leaderboard-oriented optimization.

# Biomass Prediction System with Direct Multi-Horizon Forecasting and Agentic RAG

## Project Overview

This repository presents a biomass prediction system for algae-based air purification
experiments (MICROCAP) under real laboratory constraints. It integrates a direct multi-horizon
time-series forecasting pipeline with an agentic RAG-based feature extraction system to
enable reliable modeling from limited experimental data and unstructured academic papers.

---

## System Pipeline

Raw experimental data and academic papers  
→ Data cleaning and validation  
→ DTW-based behavioral clustering  
→ Feature integration (DTW cluster, light intensity, CO₂ concentration)  
→ Direct multi-horizon forecasting (per-horizon independent models)  
→ Evaluation and laboratory usage  

In parallel, an agentic RAG pipeline extracts structured experimental variables from
unstructured documents to support downstream modeling.

---

## Key Ideas

- DTW clustering captures behavior-level temporal patterns invariant to time shifts.
- Direct multi-horizon forecasting avoids recursive error compounding by training
  independent models per forecast horizon.
- Agentic RAG performs structured feature extraction using candidate generation,
  rule-based validation, and LLM-based selection rather than direct QA.

---

## Results

- Practically acceptable accuracy under severe data limitations
- Evaluation performed per forecast horizon using RMSE, MAE, and sMAPE
- Predictions validated and used in real laboratory workflows

---

## My Role

- Data collection from academic papers
- Data cleaning and exploratory analysis
- DTW-based behavioral feature design
- Direct multi-horizon forecasting strategy
- Agentic RAG system design for feature extraction
- End-to-end system integration and evaluation

This project was developed collaboratively with another intern, with clear ownership over data processing, modeling decisions, and system design.
---

## Notes

This repository emphasizes system-level thinking, robustness, and engineering discipline.
It is not intended as a benchmark-optimized or toy demonstration.

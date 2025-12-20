# Biomass Time-Series Prediction Pipeline

## 1. Project Overview

### Problem Statement
This project focuses on predicting biomass growth in algae-based air purification systems under real laboratory constraints. The data is limited, noisy, and collected from heterogeneous academic sources, making conventional forecasting approaches unreliable due to error compounding and non-stationary biological behavior.

### Real-world Application
- Supports experimental analysis and planning for algae cultivation systems
- Designed for practical lab usage rather than offline benchmark optimization

This work was conducted after completing the Super AI Engineer Program (1-month intensive) and continued through a research internship bridging industry-level AI training and academic research deployment.

---

## 2. System Pipeline

Raw time-series data collected from academic papers  
→ Data cleaning (handling missing signals and algae death)  
→ Exploratory data analysis to identify biological behavior patterns  
→ DTW-based behavior classification  
→ Feature integration (DTW class, light intensity, CO₂ concentration)  
→ Small-data-aware train/test splitting  
→ Multi-horizon model training  
→ Biomass prediction output

---

## 3. Key Ideas

### Why Dynamic Time Warping (DTW)
Biomass growth curves exhibit similar shapes with temporal misalignment due to biological variability. DTW enables classification of these behaviors independent of time shifts, allowing high-level temporal patterns to be extracted as features rather than relying solely on raw signals.

### Why Multi-Horizon Modeling
Recursive forecasting introduces severe error compounding in small datasets. Each forecast horizon is therefore trained independently to ensure stability and reliability over longer prediction windows.

### Why Only Real Observed Data Is Used
Predicted values amplify noise and bias when reused as inputs. This pipeline strictly avoids feeding predictions back into the model, prioritizing robustness and causal correctness over artificial horizon extension.

---

## 4. Results

### Evaluation
- Achieved practically acceptable accuracy under severe data limitations
- Performance evaluated per horizon to avoid misleading aggregate metrics

### Practical Outcome
- Predictions were usable in real laboratory workflows
- Model outputs supported experimental decision-making rather than theoretical evaluation only

---

## 5. My Role

### Responsibilities
- Collected and consolidated data from multiple academic papers
- Cleaned time-series data, including handling algae death and corrupted signals
- Performed exploratory data analysis to understand biological growth behavior
- Designed and implemented DTW-based temporal behavior classification
- Engineered features including DTW classes, light intensity, and CO₂ concentration
- Designed the multi-horizon forecasting strategy
- Defined train/test splitting logic tailored to extremely limited data regimes

This project was developed collaboratively with another intern, with clear ownership over data processing, modeling decisions, and system design.

---

## Notes

This project reflects real research constraints, including limited data availability, biological noise, and deployment requirements. The emphasis is on engineering judgment, system robustness, and practical usability rather than benchmark-driven performance.

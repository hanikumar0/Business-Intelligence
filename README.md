# Business Intelligence Internship: Data Simulation and Analytics Case Study

## Project Overview
This repository contains a complete data simulation, analytics, and business intelligence solution for a car insurance portfolio. The objective is to analyze premium revenue, claim behavior, and overall portfolio risk based on a simulated dataset of 1,000,000 policy sales from January 1, 2024, to December 31, 2024.

## Business Context
The simulation models a car insurance company selling policies with varying tenures (1-4 years). The portfolio tracks these policies through their start dates in 2025 and subsequent claim activity in 2025 and early 2026. This project demonstrates high-performance data processing, actuarial modeling, and financial analytics.

## Technical Architecture
- **Data Generation**: 1,000,000 records processed using vectorized NumPy and Pandas operations for maximum efficiency.
- **Relational Logic**: Strict adherence to specific temporal and eligibility-based claim rules defined in the assignment instructions.
- **Financial Analytics**: Implementation of daily accrual logic for Earned Premium and Incurred Loss Ratio calculations.
- **Visualization**: Performance metrics and risk trends visualized using Matplotlib and Seaborn.

## Key Deliverables
- `insurance_analysis_complete.py`: The core Python simulation and analytics engine.
- `PROJECT_DOCUMENTATION.txt`: Detailed explanation of approach, assumptions, and key business insights.
- `sample_policies.csv`: Sample dataset of policy sales records.
- `sample_claims.csv`: Sample dataset of claims activity records.
- `claims_trend.png`: Visualization of monthly claim trends.
- `loss_tenure.png`: Visualization of loss ratio concentration by policy tenure.
- `tenure_dist.png`: Breakdown of the overall portfolio by policy duration.

## Analytics Summary
- **Total Portfolio Size**: 1,000,000 Policies
- **Core Insights**: 3-Year tenure policies identified as the most profitable relative to premium collected.
- **Risk Assessment**: Estimated future claim liabilities and potential impact of 5% annual frequency increases.

## Usage Instructions
1. Ensure Python 3.x is installed along with the following libraries:
   - pandas
   - numpy
   - matplotlib
   - seaborn
2. Run the main script to generate the datasets and visualizations:
   ```bash
   python insurance_analysis_complete.py
   ```
3. Review the terminal output and the generated CSV/PNG files for the complete analysis results.

## Author
Hani Kumar
Business Intelligence Internship Assignment
March 2026

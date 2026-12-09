# COGS 188 — The Usual Predictors

### Comparing AI Search Algorithms for Feature Selection in Recidivism Prediction

University of California San Diego  
COGS 188: Artificial Intelligence Algorithms | Fall 2026

---

## Team Members

- Ranya Tashkandy
- Daria Stolyarova
- Rosa Gonzalez Encinas

## Project Overview

This project investigates whether AI search algorithms can identify smaller subsets of predictors while maintaining predictive performance in recidivism forecasting.

Using data from the National Institute of Justice (NIJ), we compare hill climbing with random restarts and simulated annealing as feature selection methods for logistic regression.

Our objective is to evaluate the trade-offs between predictive performance, feature selection, computational efficiency, and fairness when predicting recorded rearrest within three years of starting parole supervision.

## Research Question

Can AI search algorithms identify a smaller subset of predictors that achieves comparable or better performance than a logistic regression model using all eligible predictors?

## Dataset

**National Institute of Justice (NIJ) Recidivism Forecasting Challenge**

The dataset contains information on individuals released from Georgia prisons between 2013 and 2015.

| Dataset Characteristics | Value |
|-------------------------|-------|
| Total observations | 25,835 |
| Original variables | 54 |
| Retained predictors | 30 |
| Numerical predictors | 12 |
| Categorical predictors | 18 |
| Encoded features | 63 |
| Recorded rearrest | 14,904 |
| No recorded rearrest | 10,931 |
| Random seed | 42 |

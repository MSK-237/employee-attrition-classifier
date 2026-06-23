# Employee Attrition Classifier

## Overview

Employee Attrition Classifier is a machine learning project that predicts the likelihood of an employee leaving a company using HR analytics data. The project analyzes workplace, compensation, satisfaction, career progression, and work-life balance factors to identify employees who may be at risk of attrition.

The model was developed using **CatBoost Classifier** and achieved a **Kaggle Public Score of 0.91005**.

## Dataset

The dataset contains employee-related information including:

- Demographics
- Compensation and salary information
- Job role and department
- Work experience
- Career progression
- Job satisfaction
- Work-life balance
- Overtime status
- Business travel frequency

### Target Variable

**Attrition**

- 0 → Employee Stays
- 1 → Employee Leaves

## Feature Engineering

Additional features were created to improve predictive performance:

- **income_per_year** = MonthlyIncome ÷ TotalWorkingYears
- **promotion_gap** = YearsAtCompany − YearsSinceLastPromotion
- **role_stability** = YearsInCurrentRole ÷ YearsAtCompany

These features were designed to capture employee compensation efficiency, promotion history, and role stability within the organization.

## Model Development

A **CatBoost Classifier** was selected because of its strong performance on tabular datasets and its ability to handle categorical variables effectively.

### Validation Strategy

- Train/Validation Split
- Stratified Sampling
- ROC-AUC Evaluation
- Feature Engineering
- Kaggle Submission Testing

## Results

| Metric | Score |
|----------|----------|
| Validation ROC-AUC | 0.7964 |
| Kaggle Public Score | 0.91005 |
| Kaggle Private Score | 0.88538 |

The model successfully identified patterns related to employee turnover and produced competitive leaderboard results.

## Streamlit Application

A Streamlit application was developed to allow users to enter employee information and receive an estimated attrition probability. The application provides both the predicted risk percentage and an interpretable risk level classification.

## Live Demo

🔗 **[Hugging Face Demo](https://huggingface.co/spaces/MSK34/employee-attrition-classifier)**

## Kaggle Notebook

🔗 **[Kaggle Notebook](https://www.kaggle.com/code/mhskaya/employee-attrition-classifier)**

## Technologies Used

- Python
- Pandas
- Scikit-Learn
- CatBoost
- Matplotlib
- Seaborn
- Streamlit
- Hugging Face Spaces

## Project Structure

```text
employee-attrition-classifier
│
├── src
│   ├── app.py
│   ├── employee_attrition_model.cbm
│   ├── feature_columns.pkl
│   └── categorical_features.pkl
│
├── README.md
├── requirements.txt
└── employee_attrition_classifier.ipynb
```

## Conclusion

This project demonstrates how machine learning can be used in HR analytics to identify employees who may be at risk of leaving an organization. The results show that factors such as compensation, career progression, work-life balance, and job stability play important roles in employee retention. The combination of feature engineering and CatBoost classification produced a strong Kaggle score and an interactive deployment for practical use.

# Predictive Modeling of Academic Pathways via Machine Learning

## 📌 Project Overview
This project applies supervised machine learning techniques to predict the duration of a Master's degree program based on academic, demographic, and socioeconomic data. Utilizing a dataset of 3,741 academic records across 29 features, the study formulates a multiclass classification problem to categorize students into three completion timelines: on-time (2 years), delayed (3-4 years), and highly delayed (>4 years). The primary objective is to evaluate model predictive capacity across different temporal stages of a student's academic journey to establish an early-warning system.

## 🛠️ Technologies & Tools
* **Language:** Python 
* **Data Manipulation:** `pandas`, `numpy`
* **Machine Learning:** `scikit-learn` (Random Forest, Decision Tree, Logistic Regression)
* **Visualization:** `matplotlib`, `seaborn` 
* **Environment:** Jupyter Notebook 

## ⚙️ Methodology
1. **Data Preprocessing & Feature Engineering:** Filtered the dataset to include only completed enrollments. Aggregated parental socioeconomic data to reduce multicollinearity and selected key features such as age of entry, geographic proximity, and first-year academic performance.
2. **Class Imbalance Handling:** Addressed natural target variable imbalance by applying the `class_weight="balanced"` parameter during model training, ensuring proportional penalization for minority class misclassifications[cite: 274, 275].
3. **Temporal Modeling Strategy:** Evaluated the models across three distinct data availability scenarios:
   * *Scenario 1:* Entry data only (socioeconomic and demographic context).
   * *Scenario 2:* Post-1st semester data (early academic performance).
   * *Scenario 3:* Post-1st year data (full year academic performance).

## 📊 Key Findings
* **Optimal Early-Warning Detection:** The study identified that the most critical predictive power emerges right after the first semester (Scenario 2). The **Random Forest** model achieved the highest global performance with a weighted **F1-score of 0.90**.
* **Minority Class Identification:** Despite being the least represented category in the dataset, the Random Forest model achieved a **1.00 Recall** for the highly delayed class (>4 years), successfully identifying all students belonging to this high-risk group.
* **Feature Importance Insights:** Model interpretability analysis revealed that the "Age of Entry" is the most determining factor for degree prolongation, closely followed by 1st-semester approval rates and grade averages. Structural context (socioeconomic status, geographic proximity) proved to have a secondary, complementary influence compared to early academic performance.

## 🚀 How to Run
1. Clone the repository:
   ```bash
   git clone [https://github.com/Madureira24/academic-pathways-prediction.git](https://github.com/Madureira24/academic-pathways-prediction.git)

## 👥 Team & Acknowledgments
This project was developed collaboratively as part of the Machine Learning coursework at the University of Trás-os-Montes and Alto Douro (UTAD) by:
* **Rui Pedro Madureira** - [GitHub](https://github.com/Madureira24) | [LinkedIn](https://www.linkedin.com/in/rui-pedro-madureira-7b857a3ba/)
* **Francisco Ruano** - [GitHub](https://github.com/franciscoruano)
* **Maria Inês Cardoso** - [GitHub](https://github.com/inscardoso)

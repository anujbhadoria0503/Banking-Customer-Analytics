# Banking Customer Analytics — Workflows

## 1. Run locally

Create an environment and install dependencies:

~~~bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
~~~

Start FastAPI from the repository root:

~~~bash
uvicorn main:app --reload
~~~

In another terminal, activate the environment and run:

~~~bash
streamlit run ui.py
~~~

The Streamlit interface calls http://127.0.0.1:8000.

## 2. Customer segmentation model development

~~~mermaid
flowchart TD
    A[Load Bank Personal Loan Modelling data] --> B[Inspect dataset]
    B --> C[Clean values and inspect outliers]
    C --> D[Select Age, Experience, Income, Family, CCAvg]
    D --> E[StandardScaler]
    E --> F[PCA retain 90 percent variance]
    F --> G[Three principal components]
    G --> H[Try K-Means k from 2 to 10]
    H --> I[Compare silhouette scores]
    I --> J[Select k equals 3]
    J --> K[Fit final K-Means]
    K --> L[Save kmeans_model.pkl]
    E --> M[Save scaler.pkl]
    F --> N[Save pca.pkl]
~~~

The notebook records a final silhouette score of approximately 0.3431.

## 3. Segmentation prediction

~~~mermaid
sequenceDiagram
    participant User
    participant UI as Streamlit
    participant API as FastAPI
    participant Router as Segmentation router
    participant Artifacts as Pickle artifacts
    User->>UI: Enter customer attributes
    UI->>API: POST /get_customer_segmentation
    API->>Router: Validate request model
    Router->>Artifacts: Load scaler, PCA and K-Means
    Router->>Router: Build five-feature array
    Router->>Router: Apply scaling and PCA
    Router->>Router: Predict cluster ID
    Router->>Router: Map ID to segment description
    Router-->>UI: Return cluster and business description
~~~

The five features passed to the model are age, experience, income, family and ccavg. Mortgage is present in the request model but is not passed to the model by the current router.

## 4. Personal-loan model development

~~~mermaid
flowchart TD
    A[Load banking dataset] --> B[Inspect and clean data]
    B --> C[Separate Personal Loan target]
    C --> D[Stratified 80/20 train-test split]
    D --> E[Random Forest classifier]
    E --> F[Predict train and test labels]
    F --> G[Calculate evaluation metrics]
    G --> H[Save personal loan model artifact]
~~~

The notebook configures RandomForestClassifier with 100 estimators, random_state=42, n_jobs=-1 and class_weight=balanced.

Recorded test results:

| Metric | Value |
|---|---:|
| Accuracy | 0.99 |
| Precision | 0.9674 |
| Recall | 0.9271 |
| F1 | 0.9468 |

Confusion matrix:

~~~text
[[901   3]
 [  7  89]]
~~~

## 5. Loan prediction request flow

~~~mermaid
sequenceDiagram
    participant User
    participant UI as Streamlit
    participant API as FastAPI
    participant Router as Loan router
    participant Model as Random Forest artifact
    User->>UI: Enter 12 customer fields
    UI->>API: POST /predict_personal_loan
    API->>Router: Validate LoanPrediction request
    Router->>Router: Build 1x12 NumPy array
    Router->>Model: Load pickle and predict
    Model-->>Router: Predicted class
    Router->>Model: Call predict_proba if available
    Model-->>Router: Probability for class 1
    Router-->>UI: Return JSON prediction and message
~~~

## 6. Request examples

Segmentation:

~~~json
{
  "age": 42,
  "experience": 18,
  "income": 125,
  "family": 3,
  "ccavg": 3.2,
  "mortgage": 120
}
~~~

Loan prediction:

~~~json
{
  "age": 42,
  "experience": 18,
  "income": 125,
  "family": 3,
  "zip_code": 90089,
  "ccavg": 3.2,
  "education": 3,
  "mortgage": 120,
  "securities_account": 1,
  "cd_account": 1,
  "online": 0,
  "creditcard": 1
}
~~~

## 7. Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | /get_customer_segmentation | Predict a customer segment |
| POST | /predict_personal_loan | Predict personal-loan class and probability |

FastAPI Swagger UI is available at http://127.0.0.1:8000/docs.

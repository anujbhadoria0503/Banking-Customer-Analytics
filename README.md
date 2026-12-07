# Banking Customer Analytics

An end-to-end banking analytics project combining customer segmentation and personal-loan classification. It includes two model-development notebooks, serialized model/preprocessing artifacts, FastAPI prediction endpoints and a Streamlit interface.

## Modules

### Customer segmentation
The Customer_Segmentation notebook works with the Bank Personal Loan Modelling dataset (5,000 rows). The workflow includes data inspection, outlier analysis, feature scaling, PCA, silhouette-based K-Means selection and cluster profiling.

- Features used for the segmentation model: Age, Experience, Income, Family and CCAvg.
- StandardScaler is fitted on those five features.
- PCA retains 90% of variance and produces three components.
- Silhouette comparison evaluates k from 2 through 10; the notebook selects k=3.
- Final recorded silhouette score: approximately 0.3431.
- Saved artifacts: kmeans_model.pkl, scaler.pkl and pca.pkl.

The API maps cluster IDs to High-Value, At-Risk and Dormant descriptions, with suggested marketing actions.

### Personal-loan classification
The Bank_classification notebook trains a RandomForestClassifier to predict the Personal Loan target. It uses a stratified 80/20 train/test split and a model configured with 100 estimators, random_state=42, n_jobs=-1 and class_weight=balanced.

Recorded notebook metrics:

| Metric | Value |
|---|---:|
| Test accuracy | 0.9900 |
| Train accuracy | 1.0000 |
| Positive-class precision | 0.9674 |
| Positive-class recall | 0.9271 |
| Positive-class F1 | 0.9468 |

Confusion matrix:

~~~text
[[901   3]
 [  7  89]]
~~~

These are the notebook's recorded results, not a guarantee of performance on unseen data.

## Architecture

~~~mermaid
flowchart TD
    User[User] --> UI[Streamlit UI]
    UI --> API[FastAPI application]
    API --> SEG[Customer Segmentation endpoint]
    API --> LOAN[Personal Loan endpoint]
    SEG --> SC[StandardScaler artifact]
    SC --> PCA[PCA artifact]
    PCA --> KM[K-Means artifact]
    KM --> OUT1[Cluster and segment details]
    LOAN --> RF[Random Forest artifact]
    RF --> OUT2[Class prediction and probability]
    OUT1 --> UI
    OUT2 --> UI
~~~

More detail: [Architecture](docs/architecture.md) and [Workflow](docs/workflow.md).

## Repository structure

~~~text
Banking-Customer-Analytics/
├── Bank_classification.ipynb
├── Customer_Segmentation.ipynb
├── main.py
├── ui.py
├── model/base_model.py
├── routers/customer_segmentation.py
├── routers/loan_classification.py
├── personal_loan_classification.pkl
├── kmeans_model.pkl
├── scaler.pkl
├── pca.pkl
└── requirements.txt
~~~

## Stack

Python, Pandas, NumPy, scikit-learn, FastAPI, Pydantic, Streamlit, Requests and Pickle.

## Setup

~~~bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
~~~

## Run

Start the API from the repository root:

~~~bash
uvicorn main:app --reload
~~~

In a second terminal:

~~~bash
streamlit run ui.py
~~~

The UI is configured to call the API at http://127.0.0.1:8000. FastAPI docs: http://127.0.0.1:8000/docs.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | /get_customer_segmentation | Predict a K-Means segment |
| POST | /predict_personal_loan | Predict personal-loan class and class-1 probability |

### Segmentation request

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

The current router constructs the model input using age, experience, income, family and ccavg. Mortgage is accepted by the request schema and UI, but is not included in the prediction feature array.

### Loan prediction request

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

The response contains prediction (0 or 1), probability for class 1 when predict_proba is available, and a human-readable message.

## Implementation notes

- The API loads pickle files at request time; it does not train models during API requests.
- Pickle paths are relative to the process working directory. Run Uvicorn from the repository root.
- The loan prediction route sends the 12 request fields directly to the loaded model; it does not apply a separate preprocessing transformer.
- The segmentation request model includes mortgage, but the current segmentation router uses only five features.
- CORS is configured to allow all origins, methods and headers in the current FastAPI application.
- Load pickle artifacts only from trusted sources.

## License

No license file was present in the repository tree when this documentation was prepared.

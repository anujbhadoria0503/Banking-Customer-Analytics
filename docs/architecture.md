# Banking Customer Analytics — Architecture

## 1. System overview

The application provides two prediction paths through a FastAPI service and a Streamlit client.

~~~mermaid
flowchart TB
    User[User] --> UI[Streamlit UI]
    UI -->|HTTP JSON| API[FastAPI :8000]
    API --> SEG[POST /get_customer_segmentation]
    API --> LOAN[POST /predict_personal_loan]
    SEG --> SC[scaler.pkl]
    SC --> PC[pca.pkl]
    PC --> KM[kmeans_model.pkl]
    KM --> SR[Cluster ID and segment metadata]
    LOAN --> RF[personal_loan_classification.pkl]
    RF --> LR[Prediction and class-1 probability]
    SR --> API
    LR --> API
    API --> UI
~~~

## 2. Application entry point

main.py creates the FastAPI application, configures CORS and registers the customer-segmentation and loan-classification routers. The API loads saved pickle artifacts; it does not train models at request time.

## 3. Customer segmentation

Training notebook: Customer_Segmentation.ipynb  
Serving route: POST /get_customer_segmentation

The notebook selects Age, Experience, Income, Family and CCAvg, scales them with StandardScaler, and applies PCA with 90% variance retention. The five scaled features are reduced to three principal components.

~~~mermaid
flowchart TD
    Data[Bank customer dataset] --> Prep[Data inspection and cleaning]
    Prep --> Features[Select five customer features]
    Features --> Scale[StandardScaler]
    Scale --> PCA[PCA retain 90 percent variance]
    PCA --> Reduced[Three principal components]
    Reduced --> Search[Silhouette comparison k=2 to 10]
    Search --> Fit[K-Means with k=3]
    Fit --> Save[Save K-Means model]
    Scale --> SaveScale[Save scaler]
    PCA --> SavePCA[Save PCA]
    Request[API customer input] --> Vector[Build five-feature vector]
    Vector --> LoadScale[Load scaler and transform]
    LoadScale --> LoadPCA[Load PCA and transform]
    LoadPCA --> Predict[Load K-Means and predict]
    Predict --> Label[Map cluster ID to segment description]
~~~

The notebook selects three clusters and records a final silhouette score of about 0.3431. The API maps cluster IDs to High-Value, At-Risk and Dormant descriptions and returns characteristics, marketing strategy and potential ROI text.

The request model also contains mortgage, but the current router builds its model array from only age, experience, income, family and ccavg.

## 4. Personal-loan classification

Training notebook: Bank_classification.ipynb  
Serving route: POST /predict_personal_loan

~~~mermaid
flowchart TD
    Data[Bank Personal Loan Modelling data] --> Clean[Inspect and clean]
    Clean --> Split[Stratified 80/20 split]
    Split --> RF[RandomForestClassifier]
    RF --> Eval[Accuracy, confusion matrix, precision, recall and F1]
    RF --> Save[Save personal_loan_classification.pkl]
    Input[12 customer attributes] --> Array[Construct 1x12 NumPy array]
    Array --> Model[Load saved classifier]
    Model --> Class[Predict class]
    Model --> Prob[Predict probability when supported]
    Class --> Result[Prediction response]
    Prob --> Result
~~~

The notebook uses a Random Forest with 100 estimators, random_state 42, all available CPU cores and balanced class weights. Its recorded test results are 0.99 accuracy, 0.9674 precision, 0.9271 recall and 0.9468 F1 for the positive class.

The API passes the 12 input features directly to the saved model. The current route does not load a separate scaler.

## 5. Model artifacts

| Artifact | Module | Purpose |
|---|---|---|
| scaler.pkl | Segmentation | Standardize the five selected features |
| pca.pkl | Segmentation | Transform standardized values into PCA space |
| kmeans_model.pkl | Segmentation | Predict the cluster ID |
| personal_loan_classification.pkl | Loan prediction | Predict class and probability |

## 6. API contracts

| Endpoint | Request model | Response |
|---|---|---|
| /get_customer_segmentation | Customer_Segmentation | Cluster ID, segment, characteristics, marketing strategy and potential ROI |
| /predict_personal_loan | LoanPrediction | Prediction, class-1 probability when available, and message |

The Pydantic request models are defined in model/base_model.py.

## 7. Runtime and implementation notes

- FastAPI default address: http://127.0.0.1:8000.
- Streamlit API base URL: http://127.0.0.1:8000.
- The UI provides separate tabs for segmentation and loan prediction.
- Pickle files are loaded using relative paths; run the API from the repository root.
- CORS currently allows all origins, methods and headers.
- Pickle artifacts should only be loaded from trusted sources.

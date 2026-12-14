# MLBench — Multi-Modal Machine Learning Benchmark

MLBench is a university machine learning project that compares supervised and unsupervised learning across numerical, image, and text data. It covers data exploration, preprocessing, feature extraction, model training, hyperparameter tuning, evaluation, and interactive prediction through a unified Streamlit application.

## Project Overview

| Part | Task | Models |
|---|---|---|
| A — Numerical | Used-car price prediction (INR) | Linear Regression, NumPy Linear Regression, KNN Regressor, Ensemble |
| B — Images | Scene classification and clustering | Logistic Regression, KNN Classifier, K-Means |
| C — Text | SMS spam detection | Logistic Regression, Linear SVM, Ensemble |
| D — GUI | Interactive inference and model comparison | Streamlit |

## Datasets

| Part | Dataset | Source |
|---|---|---|
| A | Vehicle Dataset from CarDekho | [Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho) |
| B | Intel Image Classification | [Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification/) |
| C | SMS Spam Collection | [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) |

The numerical and text datasets are included in their respective `data/` directories. The full image dataset and generated intermediate image files are excluded from Git because of their size. Selected demo images, saved models and the image evaluation split are included.

## Methodology and Results

### Part A — Numerical Regression

The target is the used car's selling price in Indian rupees (INR). The workflow includes exploratory analysis, missing-value handling, conversion of numerical attributes, categorical encoding, scaling and feature engineering. Linear Regression is also implemented using NumPy as a from-scratch bonus. The numerical ensemble averages the predictions of Linear Regression and KNN.

Models are compared using MAE, RMSE, R², actual-versus-predicted plots and residual analysis. The following results are from `04_models_comparison.ipynb` on the final test set.

| Model | MAE (INR) ↓ | RMSE (INR) ↓ | R² ↑ |
|---|---:|---:|---:|
| Linear Regression | 84,846.55 | 172,360.37 | 0.8911 |
| Linear Regression (NumPy) | 87,446.07 | 173,737.32 | 0.8894 |
| KNN Regressor | 85,587.94 | 171,041.60 | 0.8928 |
| **Ensemble** | **76,555.63** | **151,793.07** | **0.9156** |

The ensemble achieves the lowest MAE and RMSE and the highest R² in the final comparison. Individual predictions can still favor a different model.

### Part B — Image Classification and Clustering

Five scene classes are used: **forest, glacier, mountain, sea and street**. The buildings class is excluded.

- Images are converted to RGB, resized to 128 × 128 and normalized to the [0, 1] range.
- HOG (1,764 features) and RGB histograms (48 features) produce 1,812 features per image.
- StandardScaler and PCA (95% explained variance) reduce the representation to 415 features; the transformations are fitted using training data only.
- A balanced subset of 3,500 images is split into 2,450 training, 525 validation and 525 internal test images. A separate external test set contains 2,563 images.
- Logistic Regression is tuned over regularization parameter C; the selected value is 0.001. KNN is tuned over neighbor count, weights and distance metric; the selected configuration is k=5, uniform weights and Euclidean distance.

| Model | Validation accuracy | Internal test accuracy | External test accuracy |
|---|---:|---:|---:|
| **Logistic Regression** | **75.4%** | **79.81%** | **73.98%** |
| KNN Classifier | 55.0% | 57.14% | 52.40% |

Logistic Regression generalizes better in the recorded classification experiments. KNN shows substantial confusion between scene categories, especially street and forest. Confusion matrices and per-class precision, recall and F1-scores are available in the saved evaluation outputs.

#### K-Means

K-Means groups images without using class labels during fitting. Clusters are mapped to their majority training class afterward for evaluation. The saved pipeline uses L2 normalization before clustering.

| Metric | Internal test set (525 images) |
|---|---:|
| Number of clusters | 5 |
| Mapped accuracy | 66.5% |
| Silhouette score | 0.0444 |

| Cluster | Mapped class |
|---|---|
| 0 | Mountain |
| 1 | Glacier |
| 2 | Sea |
| 3 | Street |
| 4 | Forest |

The low silhouette score indicates overlapping clusters in the feature space. The selected 15-image GUI demonstration is illustrative and does not represent overall test accuracy.

### Part C — Text Classification

The task is binary SMS classification: **Ham (0)** and **Spam (1)**. Cleaning includes lowercasing, removing HTML tags, URLs, punctuation and numbers, stopword filtering and Porter stemming. Bag of Words and TF-IDF were explored; the final models use TF-IDF.

After cleaning and duplicate removal, the dataset contains 5,155 messages (4,513 Ham and 642 Spam). The stratified split contains 4,124 training and 1,031 test messages. The final training vocabulary contains 5,591 features. Hyperparameters are selected using training-set cross-validation with F1 scoring. The final comparison uses Logistic Regression (C=1000), Linear SVM (C=10) and an ensemble.

| Model | Test accuracy | Spam precision | Spam recall | Spam F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 98.55% | 0.9748 | 0.9063 | 0.9393 |
| **Linear SVM** | **98.93%** | **0.9916** | **0.9219** | **0.9555** |
| Ensemble | 98.64% | 0.9914 | 0.8984 | 0.9426 |

Linear SVM gives the best recorded accuracy and spam F1-score. The ensemble does not improve upon the strongest individual text classifier.

## Repository Structure

```text
MLBench-Multi-Modal-Machine-Learning-Benchmark/
├── admin/
│   ├── contribution_table.md
│   └── cover_sheet.docx
├── part_a_numerical/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_encoding_scaling.ipynb
│   ├── 04_models_comparison.ipynb
│   ├── data/processed/
│   ├── linear_regression/
│   ├── knn_regression/
│   └── ensemble/
├── part_b_images/
│   ├── data.ipynb
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing_features.ipynb
│   ├── 03_models_tuning.ipynb
│   ├── 04_kmeans_clustering.ipynb
│   ├── figures/
│   ├── models/part_b/
│   └── processed/splits/splits.npz
├── part_c_text/
│   ├── data/
│   ├── Logistic_Regression_.ipynb
│   ├── Linear_SVM_Member6.ipynb
│   ├── model_comparison.csv
│   └── saved model files (.pkl)
├── gui/
│   ├── app.py
│   ├── examples/images/
│   └── tabs/
│       ├── tab_numerical.py
│       ├── tab_image.py
│       └── tab_text.py
├── report/
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Running the GUI

Python 3.12 is recommended for the environment used in the local demonstrations. Run the commands from the repository root.

```bash
git clone https://github.com/janaadarwish/MLBench-Multi-Modal-Machine-Learning-Benchmark.git
cd MLBench-Multi-Modal-Machine-Learning-Benchmark
python -m venv .venv
```

Activate the virtual environment (Windows PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install streamlit scikit-learn scikit-image joblib plotly Pillow nltk jupyter ipykernel
python -m nltk.downloader stopwords
```

The second install command supplies dependencies missing from the original requirements file; it can be omitted once the requirements file is complete. Use the same scikit-learn version used to train the saved models wherever possible, because serialized models are not guaranteed to work across versions.

Launch the application:

```bash
python -m streamlit run gui/app.py
```

Open the local URL printed in the terminal (normally `http://localhost:8501`). The GUI loads saved models and preprocessing objects rather than retraining them. The complete raw image dataset is not required for GUI demos when the saved assets and image split are present.

### GUI Features

- **Numerical:** select a dataset example or manually enter car specifications; compare four predicted prices and view a prediction chart.
- **Image Classification:** select a demo image or upload a new image; compare Logistic Regression and KNN predictions, confidence scores and evaluation metrics.
- **K-Means:** choose a demo image group or upload multiple images; view cluster assignments, mapped labels, cluster sizes and silhouette score when defined.
- **Text:** select a demo SMS or type a custom message; choose Logistic Regression or Linear SVM to predict Spam or Ham. Probability confidence is displayed only when supported by the selected model.

### Manual Testing

Selected GUI examples were tested for car-price prediction, image classification, clustering and SMS classification. Both image classifiers correctly identified selected Forest and Street examples. The 15-image K-Means demo produced five groups of three images. Both text classifiers correctly classified selected Ham and Spam messages. Demo results are separate from the full test-set metrics reported above.

## Reproducing the Notebook Experiments

Start Jupyter from the repository root:

```bash
python -m jupyter lab
```

### A — Numerical

Run the notebooks in dependency order, using the notebook's own directory as the working directory:

1. `part_a_numerical/01_eda.ipynb`
2. `part_a_numerical/02_preprocessing.ipynb`
3. `part_a_numerical/03_encoding_scaling.ipynb`
4. `part_a_numerical/linear_regression/01_model_training.ipynb`
5. `part_a_numerical/linear_regression/02_evaluation_plots.ipynb`
6. `part_a_numerical/linear_regression/03_from_scratch.ipynb`
7. `part_a_numerical/knn_regression/01_knn_regressor_tuning.ipynb`
8. `part_a_numerical/knn_regression/02_evaluation_plots.ipynb`
9. `part_a_numerical/ensemble/01_ensemble_model.ipynb`
10. `part_a_numerical/04_models_comparison.ipynb`

### B — Images

Download the Intel dataset from the link above or use `part_b_images/data.ipynb` to download it using KaggleHub. The download notebook prints the dataset location; it does not automatically populate the expected training and test directories.

Copy the class folders from the downloaded `seg_train/seg_train/` and `seg_test/seg_test/` directories into `part_b_images/data/train/` and `part_b_images/data/test/`, respectively. Each should contain the class folders directly, not an additional nested `seg_train` or `seg_test` folder. The notebooks select the five required classes.

Run in order from `part_b_images/`:

1. `01_data_exploration.ipynb`
2. `02_preprocessing_features.ipynb`
3. `03_models_tuning.ipynb`
4. `04_kmeans_clustering.ipynb`

Keep generated image data local. Do not commit the entire raw or processed dataset. If retraining, keep the saved preprocessor, models, evaluation split and reported results synchronized.

### C — Text

The raw SMS dataset is available at `part_c_text/data/spam.csv`.

1. Run `Logistic_Regression_.ipynb` for cleaning, feature comparison, tuning and Logistic Regression.
2. Run `Linear_SVM_Member6.ipynb` for TF-IDF, Linear SVM tuning, ensemble and final model comparison.

The text notebooks contain Google Colab upload and Google Drive paths. Run them in Colab with the expected files or adapt those paths to the local `part_c_text/` files before running in Jupyter. The GUI itself uses repository-relative paths and does not require Colab.

## Team Members and Contributions

| Member | Name | GitHub | Contribution |
|---|---|---|---|
| 1 | Tasneem Khaled | [@Tasneem-Khaled](https://github.com/Tasneem-Khaled) | Numerical EDA/cleaning, Linear Regression, plots, NumPy scratch, Numerical GUI |
| 2 | Jana (0xJana) | [@0xJana](https://github.com/0xJana) | Numerical encoding/scaling, KNN regression and tuning, evaluation and plots, Ensemble, Image GUI |
| 3 | Jana Darwish | [@janaadarwish](https://github.com/janaadarwish) | Image loading/resizing, Logistic Regression and tuning, evaluation, K-Means and tuning |
| 4 | Ahmed Hassan | [@Ahmed-Hassan2005](https://github.com/Ahmed-Hassan2005) | Image normalization and feature extraction, KNN classification and tuning, evaluation, K-Means evaluation and Silhouette Score |
| 5 | Abdulrahman Ahmed | [@AbdelrahmanAhmed301](https://github.com/AbdelrahmanAhmed301) | Text cleaning, Logistic Regression and tuning, evaluation, Text GUI |
| 6 | Abdulrahman Alwakeel | [@alwakeeeel](https://github.com/alwakeeeel) | TF-IDF, Linear SVM and tuning, evaluation, final GUI integration |

## Technologies

Python · NumPy · pandas · scikit-learn · scikit-image · Pillow · NLTK · Matplotlib · Seaborn · Plotly · Streamlit · Joblib · Jupyter · Git/GitHub

## Report

The project documentation and final report belong in the `report/` directory. The contribution table and cover sheet belong in `admin/`.

---

**Machine Learning Course Project — Academic Year 2026–2027**

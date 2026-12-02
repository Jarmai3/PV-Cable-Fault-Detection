# MACHINE LEARNING-BASED CABLE FAULT DETECTION IN PV SYSTEM USING LOCALOUTLIER FACTOR

**Project Author:** Adamu Nasiru Jarmai

## Overview
This project is a machine-learning-based application designed to detect abnormal operating conditions in a photovoltaic (PV) system using electrical and environmental measurements from two PV strings. It uses **Local Outlier Factor (LOF)** to identify measurements that differ from patterns learned from normal operating data.

When LOF flags a measurement as anomalous, the application uses a **Support Vector Machine (SVM)** model to classify the detected condition into one of the dataset's combined string-condition categories: S1 only, S2 only, or both strings. The application provides a Streamlit interface and stores prediction records in a MySQL database.

> **Note:** The system's predictions are model-based indications and should not be treated as proof of physical cable damage. Physical inspection and appropriate electrical testing are required.

## Features
- **LOF-based detection:** Detects abnormal measurements relative to the normal training data.
- **SVM-based classification:** When LOF flags an anomaly, SVM predicts one of the combined string-condition labels.
- **Streamlit interface:** Enter PV measurements and view prediction results.
- **Model performance page:** Displays reported evaluation metrics and confusion matrices.
- **MySQL database:** Stores measurements and model outputs.
- **Database records page:** Displays saved prediction records.
- **Desktop packaging support:** Resource-path handling is included to support packaging (for example, with PyInstaller), subject to configuration and testing.

## Input Features

| Feature | Description |
|---|---|
| `I1` | String 1 current |
| `I2` | String 2 current |
| `V1` | String 1 voltage |
| `V2` | String 2 voltage |
| `Irr` | Solar irradiance |
| `T1` | String 1 temperature |
| `T2` | String 2 temperature |
| `P1` | String 1 power |
| `P2` | String 2 power |

Use values and units consistent with those used when training the models.

## Detection and Classification Workflow
1. The user enters the nine PV measurements.
2. The input is transformed using the saved LOF scaler.
3. LOF evaluates the scaled measurements:
   - `1`: no anomaly detected.
   - `-1`: anomaly detected.
4. If LOF detects an anomaly, SVM predicts a combined string-condition class:
   - `1`: S1 cable only (as mapped in the application).
   - `2`: S2 cable only.
   - `3`: both strings.
5. The measurements and model outputs are saved to MySQL.

The LOF model is trained using normal training measurements. The SVM model is trained using fault-condition data and the combined labels derived from the dataset.

## Technologies Used
- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib
- MySQL
- `mysql-connector-python`

## Project Structure
```text
project/
├── app.py
├── database.py
├── lof_model.joblib
├── lof_scaler.joblib
├── svm_model.joblib
├── sample_datacsv.csv
└── requirements.txt
```
The names above reflect files expected by the application; the actual folder may contain additional training files or scripts.

## Installation and Setup

### 1. Download or clone the project
Download the project files to your computer.

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
```
Activate it on Windows:
```bash
venv\\Scripts\\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```
If no `requirements.txt` is available:
```bash
pip install streamlit pandas numpy joblib scikit-learn mysql-connector-python
```

### 4. Set up MySQL
Create a database named `cable_system` and a table named `cable_table` matching the columns used by `database.py`.

The application currently connects using:
- Host: `localhost`
- User: `root`
- Password: empty string (as configured in source)
- Database: `cable_system`

Change the database credentials in `database.py` if your MySQL setup differs. Avoid using an empty password in production environments.

### 5. Ensure model and data files are available
Place the following files where the application expects them:
- `lof_model.joblib`
- `lof_scaler.joblib`
- `svm_model.joblib`
- `sample_datacsv.csv`

### 6. Run the application
```bash
streamlit run app.py
```
Streamlit will provide a local URL in the terminal/browser.

## Application Pages

### Fault Prediction
Enter PV measurements and submit them for detection. If LOF flags an anomaly, SVM is used for the combined string-condition classification.

### Model Performance
Displays the metrics and confusion matrices configured in the application. These are static display values in the current interface and are not recalculated on each run.

### About
Provides a brief explanation of the models and their intended use.

### Database Records
Displays records retrieved from the MySQL `cable_table`.

## Model Evaluation

The current application displays the following reported results:

### LOF — Fault Detection
| Metric | Reported value |
|---|---:|
| Accuracy | 96.00% |
| Fault Precision | 98.65% |
| Fault Recall | 96.45% |
| Fault F1-score | 97.54% |

### SVM — Fault-condition classification
| Metric | Reported value |
|---|---:|
| Accuracy | 98.17% |
| Weighted Precision | 98.17% |
| Weighted Recall | 98.17% |
| Weighted F1-score | 98.17% |

These figures are currently displayed by the application and should be checked against the final evaluation output before being used in formal reports.

## Database Storage
The application stores:
- Current (`I1`, `I2`)
- Voltage (`V1`, `V2`)
- Irradiance (`Irr`)
- Temperature (`T1`, `T2`)
- Power (`P1`, `P2`)
- LOF output (`lof_result`)
- SVM output (`svm_result`)

The SVM result is set to `0` when LOF does not detect an anomaly, indicating that SVM was not run for that prediction.

## Limitations
- LOF detects abnormal patterns; it does not independently confirm physical cable damage.
- SVM outputs the combined string-condition labels used during training, rather than a verified physical diagnosis.
- Performance depends on training data, feature quality, and consistency of measurement units.
- The Model Performance page displays static metrics.
- The database configuration is local and may need adjustment for other MySQL environments.

## Author
**Adamu Nasiru Jarmai**

Machine Learning-Based Cable Fault Detection in PV System Using LocalOutlierFactor.
# PV-Cable-Fault-Detection


# Battlefield Casualty Triage Optimization Using AI

> **An AI-assisted decision-support system for real-time casualty monitoring, severity prediction, triage prioritization, and resource-aware treatment sequencing during battlefield and mass-casualty situations.**

---

## 📌 Project Overview

In battlefield and mass-casualty incidents, the number of casualties can quickly exceed the available medical personnel, equipment, and treatment capacity. Traditional manual triage relies heavily on visual assessment and static paper-based records, which may become outdated as a casualty's condition changes.

This project proposes an **AI-assisted Battlefield Casualty Triage Optimization System** that combines wearable medical sensors, Machine Learning, FastAPI, and Flutter to provide real-time, data-driven decision support to medics.

The system collects vital signs from casualties, analyzes their physiological condition using an ML-based severity model, prioritizes casualties according to urgency, and assists medics in determining an efficient treatment sequence under limited resources.

> ⚠️ **Disclaimer:** This is an academic/prototype decision-support system. It is not a certified medical device and does not replace trained medical professionals, established triage protocols, or clinical judgment.

---

## 🎯 Problem Statement

Mass-casualty situations can overwhelm available medical resources, making rapid and accurate triage difficult.

Traditional approaches face several challenges:

* **Static Triage:** Paper tags capture a casualty's condition at a single point in time.
* **Human Bottleneck:** Manual assessment becomes difficult when the number of casualties exceeds available medics.
* **Subjective Decisions:** High-pressure conditions can lead to inconsistent severity assessment.
* **Limited Resource Optimization:** Traditional triage does not dynamically optimize treatment order based on available resources.
* **Rapid Deterioration:** A casualty's condition can change significantly after initial assessment.

---

## 💡 Proposed Solution

The proposed system uses **real-time physiological data and Machine Learning** to assist medics in making faster and more consistent triage decisions.

### Core Workflow

```text
Wearable Medical Sensors
          ↓
   Vital Sign Collection
          ↓
      ESP32 / IoT Layer
          ↓
      FastAPI Backend
          ↓
   Data Preprocessing
          ↓
   ML Severity Prediction
          ↓
   Triage Prioritization
          ↓
 Resource-Aware Treatment
      Optimization
          ↓
    Flutter Medic App
```

---

## 🔑 Key Features

* Real-time casualty vital-sign monitoring
* Heart rate and SpO₂ monitoring
* Blood pressure monitoring
* Body-temperature monitoring
* ML-based severity/risk scoring
* Automatic triage prioritization
* Critical-condition alerts
* Dynamic casualty ranking
* Resource-aware treatment sequencing
* Flutter-based medic dashboard
* FastAPI REST backend
* Centralized casualty and sensor-data storage
* ML model performance evaluation

---

## 🏗️ System Architecture

```text
┌─────────────────────────────┐
│     WEARABLE SENSORS        │
│                             │
│  HR | SpO₂ | BP | Temp      │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│       ESP32 CONTROLLER      │
│                             │
│ Data Collection & Transfer  │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│       FASTAPI BACKEND       │
│                             │
│ API | Validation | Storage  │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│       ML SEVERITY MODEL     │
│                             │
│ Preprocessing               │
│ Severity Prediction         │
│ Risk Score                  │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│    TRIAGE ENGINE            │
│                             │
│ Critical | High             │
│ Moderate | Low              │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│ RESOURCE OPTIMIZATION       │
│                             │
│ Medics | Beds | Transport   │
│ Treatment Capacity          │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│     FLUTTER MEDIC APP       │
│                             │
│ Priority | Vitals | Alerts  │
│ Casualty Status | Guidance  │
└─────────────────────────────┘
```

---

## 🩺 Medical Parameters

The prototype is designed around commonly monitored physiological parameters:

| Parameter               | Purpose                                      |
| ----------------------- | -------------------------------------------- |
| **Heart Rate (HR)**     | Indicates cardiovascular stress              |
| **SpO₂**                | Indicates blood oxygen saturation            |
| **Blood Pressure (BP)** | Provides cardiovascular status               |
| **Temperature**         | Helps identify abnormal physiological states |
| **Respiratory Rate**    | Supports assessment of respiratory condition |

The final set of parameters depends on the available dataset and sensor hardware.

---

## 🤖 Machine Learning Pipeline

The ML component follows a standard prediction pipeline:

```text
Raw Sensor Data
      ↓
Data Validation
      ↓
Missing Value Handling
      ↓
Feature Processing
      ↓
Feature Scaling
      ↓
ML Model
      ↓
Severity Score
      ↓
Triage Category
      ↓
Priority Ranking
```

### Possible ML Models

The project can evaluate multiple supervised learning algorithms, such as:

* Logistic Regression
* Decision Tree
* Random Forest
* XGBoost
* Support Vector Machine
* Neural Networks

The final model should be selected based on performance, interpretability, computational requirements, and validation results.

---

## 🚨 Triage Output

The system generates an AI-assisted priority classification for each casualty.

Example:

| Casualty | Severity Score | Priority |
| -------- | -------------: | -------- |
| C001     |           0.92 | Critical |
| C002     |           0.78 | High     |
| C003     |           0.55 | Moderate |
| C004     |           0.31 | Low      |

> The scores shown above are illustrative examples and are **not clinically validated thresholds**.

---

## 📱 Flutter Medic Dashboard

The Flutter application provides medics with a centralized view of casualty information.

### Dashboard Components

* Casualty ID
* Current vital signs
* Severity score
* Triage category
* Priority ranking
* Critical alerts
* Treatment status
* Resource availability
* Recommended treatment sequence

The interface is designed to present the most important information quickly in high-pressure environments.

---

## ⚙️ Hardware Requirements

| Component                 | Recommended Product | Purpose                                           |
| ------------------------- | ------------------- | ------------------------------------------------- |
| **Microcontroller**       | ESP32 DevKit V1     | Sensor data collection and wireless communication |
| **Pulse & SpO₂ Sensor**   | MAX30102            | Heart rate and SpO₂ measurement                   |
| **Temperature Sensor**    | MAX30205            | Body-temperature measurement                      |
| **Blood Pressure Sensor** | Digital BP Sensor   | Blood-pressure measurement                        |
| **Android Smartphone**    | Android Device      | Runs Flutter medic application                    |
| **Laptop/PC**             | 8 GB+ RAM           | ML, backend and application development           |

For early development, **simulated or synthetic sensor data** can be used instead of physical sensors.

---

## 💻 Software Requirements

| Category           | Technology               |
| ------------------ | ------------------------ |
| Programming        | Python                   |
| Machine Learning   | Scikit-learn             |
| Data Processing    | Pandas, NumPy            |
| Backend            | FastAPI, Uvicorn         |
| Mobile Application | Flutter, Dart            |
| Database           | SQLite / PostgreSQL      |
| Development        | VS Code / Android Studio |
| Version Control    | Git & GitHub             |

---

## 📊 Expected Output

The completed prototype is expected to:

1. Collect real-time casualty vital signs.
2. Process and validate physiological data.
3. Generate an ML-based severity score.
4. Classify and prioritize casualties.
5. Generate alerts for potentially critical conditions.
6. Assist with resource-aware treatment sequencing.
7. Display real-time information through the Flutter medic dashboard.

### Expected System Flow

```text
Sensor Data
    ↓
Severity Score
    ↓
Triage Category
    ↓
Priority Ranking
    ↓
Resource-Aware Treatment Sequence
    ↓
Medic Decision Support
```

---

## 📚 Literature Review & Research Gap

Existing research has explored:

* Traditional mass-casualty triage systems
* Machine-learning-based clinical deterioration prediction
* AI-assisted emergency triage
* Wearable continuous vital-sign monitoring
* AI-based decision-support systems
* Battlefield medical applications

However, these areas are often investigated independently.

### Research Gap

The proposed project focuses on integrating:

**Real-Time Sensors + Machine Learning + Triage Prioritization + Resource Optimization + Medic Mobile Application**

into a single decision-support prototype designed for mass-casualty and battlefield scenarios.

---

## 📈 Evaluation Metrics

### Machine Learning Evaluation

The ML model can be evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score
* ROC-AUC
* Confusion Matrix

### System Evaluation

The overall system can be evaluated using:

* Prediction latency
* Sensor-to-dashboard delay
* API response time
* Alert response time
* Priority-ranking consistency
* False-alert rate

---

## 🗓️ Project Timeline

| Phase                                    | Duration    |
| ---------------------------------------- | ----------- |
| Literature Review & Requirement Analysis | Weeks 1–2   |
| Dataset Collection & Preparation         | Weeks 2–4   |
| ML Model Development                     | Weeks 4–6   |
| Model Evaluation                         | Weeks 6–7   |
| FastAPI Backend Development              | Weeks 6–8   |
| Flutter Application Development          | Weeks 7–9   |
| Triage & Resource Optimization           | Weeks 9–10  |
| System Integration                       | Weeks 10–11 |
| Testing & Validation                     | Weeks 10–11 |
| Documentation & Final Presentation       | Weeks 11–12 |

---

## 🌍 Sustainable Development Goals

### SDG 3 – Good Health and Well-being

The project supports improved emergency medical response by providing AI-assisted monitoring and triage decision support.

### SDG 16 – Peace, Justice and Strong Institutions

The project explores technology-assisted emergency-response systems that can improve coordination, efficiency and decision-making during critical situations.

---

## 📁 Project Structure

```text
battlefield-casualty-triage-ai/
│
├── backend/
│   ├── main.py
│   ├── api/
│   └── models/
│
├── ml/
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── saved_model/
│
├── dataset/
│   └── README.md
│
├── flutter_app/
│   └── ...
│
├── hardware/
│   └── sensor_code/
│
├── docs/
│   ├── literature_review/
│   └── architecture/
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Future Scope

* Integration with additional medical sensors
* Real-time IoT sensor streaming
* Advanced time-series ML models
* Edge AI for environments with limited connectivity
* Improved resource-optimization algorithms
* GPS-based casualty location tracking
* Multi-device medic coordination
* Explainable AI for triage recommendations
* Extensive validation using representative datasets
* Integration with established clinical triage protocols

---

## 🔒 Safety & Ethical Considerations

This project handles potentially sensitive medical information and therefore emphasizes:

* Use of anonymized or synthetic datasets
* Protection of patient information
* Human oversight of AI recommendations
* Model transparency and explainability
* Appropriate validation before real-world use
* Compliance with applicable medical-device and data-protection requirements

The system is intended to **assist trained medical personnel**, not autonomously diagnose or determine clinical treatment.

---

## 📖 References

1. World Health Organization (WHO) – Interagency Integrated Triage Tool.
2. World Health Organization (WHO) – Facility-Based Mass Casualty Triage Guidance.
3. Muralitharan et al. – Machine Learning-Based Early Warning Systems for Clinical Deterioration.
4. Systematic reviews of Machine Learning and NLP for Emergency Department Triage.
5. Research on wearable continuous vital-sign monitoring.
6. Research on AI and Machine Learning applications in emergency medicine.
7. Research on Artificial Intelligence for Battlefield Triage.

---

## 👨‍💻 Project Status

**Status:** 🚧 Under Development

The current project is being developed as an academic prototype. ML development, sensor integration, FastAPI backend, Flutter application, and system integration are being implemented and evaluated incrementally.

---

## ⭐ Project Objective

> **To develop an AI-assisted battlefield triage system that transforms real-time physiological data into actionable severity scores, casualty priorities, and resource-aware treatment recommendations to support medics during mass-casualty situations.**

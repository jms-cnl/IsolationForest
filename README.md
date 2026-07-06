
# Isolation Forest Anomaly Detection Dashboard

> A real-time host telemetry monitoring and anomaly detection system built with Python, Dash, Plotly, and Isolation Forest.

![Python](https://img.shields.io/badge/Python-3.12+-blue?logo=python)
![Dash](https://img.shields.io/badge/Dash-Plotly-3F4F75?logo=plotly)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Isolation%20Forest-orange?logo=scikitlearn)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview

This application monitors live host telemetry and detects anomalous behavior using an Isolation Forest model trained on a normal system baseline. It provides a real-time dashboard for monitoring CPU, RAM, network, and disk activity while visualizing anomaly scores.

## Features

- Real-time telemetry dashboard
- Baseline calibration and validation
- Isolation Forest anomaly detection
- Model save/load support
- Local stress-testing utility
- Live anomaly score visualization



## Screenshots

### Dashboard (Idle)

![Dashboard Idle](screenshots/dashboard-idle.png)

### Calibration

![Calibration](screenshots/dashboard_calibration.png)

### Normal Monitoring

![Normal Monitoring](screenshots/dashboard_normal.png)

### Anomaly Detection

![Anomaly Detection](screenshots/dashboard_anomaly.png)

### Stress Test Utility

![Stress Test](screenshots/stress_test_terminal.png)

## Technology Stack

- Python 3.12+
- Dash & Plotly
- scikit-learn
- pandas
- psutil
- GPUtil
- joblib

## Project Structure

```
app.py                  # Dashboard
local_stress_test.py    # Stress-test generator
check_disk.py           # Disk monitoring helper
if_model.pkl            # Saved Isolation Forest model
scaler.pkl              # Saved StandardScaler
requirements.txt
LICENSE
README.md
```

## Installation

```bash
pip install -r requirements.txt
python app.py
```

Open:

http://127.0.0.1:8050

## Usage

### 1. Start the dashboard

```bash
python app.py
```

### 2. Calibrate

Allow the dashboard to complete Warm-up, Training, and Validation before monitoring.

### 3. Run stress tests

Mixed workload:

```bash
python local_stress_test.py --mode mixed
```

CPU only:

```bash
python local_stress_test.py --mode cpu
```

Disk:

```bash
python local_stress_test.py --mode disk-sustained
```

UDP network:

```bash
python local_stress_test.py --mode udp
```

## Calibration Workflow

1. Sensor warm-up
2. Normal baseline collection
3. Validation against false positives
4. Monitoring
5. Save trained model

## Repository Topics

isolation-forest, anomaly-detection, machine-learning, cybersecurity,
dashboard, dash, plotly, telemetry, python

## Tested Environment

- Windows 11
- Python 3.12+

## Future Improvements

- Historical logging
- Export anomaly reports
- Email alerts
- Docker deployment
- Multi-host monitoring

## License

Released under the MIT License.

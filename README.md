# 🛡️ Intrusion Detection System (IDS)

A cybersecurity machine learning project that detects malicious network traffic by classifying connections as **Normal** or various **Attack types** (DoS, Probe, R2L, U2R).

## 📌 Project Overview

Intrusion Detection Systems are a critical component of network security. This ML-powered IDS analyzes network connection features to detect attacks in real time.

## 🧠 What I Built

- Simulated 5,000 network connections across 5 traffic types
- Built feature engineering for key network metrics
- Trained a **Random Forest Classifier** to detect intrusions
- Created a real-time detection simulation for live connections

## 🎯 Attack Types Detected

| Attack | Description |
|--------|-------------|
| **DoS** | Denial of Service — flood attack to crash servers |
| **Probe** | Port scanning to find vulnerabilities |
| **R2L** | Remote to Local — unauthorized remote access |
| **U2R** | User to Root — privilege escalation attack |

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | ~95%+ |
| Algorithm | Random Forest (100 trees) |
| Features Used | 10 network traffic features |

## 🔑 Key Detection Features

- `serror_rate` — SYN error rate (high = DoS/Probe)
- `count` — Connections to same host (high = flood attack)
- `num_compromised` — Compromised conditions (high = U2R)
- `num_failed_logins` — Failed login attempts (high = R2L)
- `logged_in` — Whether connection authenticated

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Pandas & NumPy | Data generation & processing |
| Scikit-learn | Random Forest + preprocessing |
| Matplotlib & Seaborn | Security dashboard |

## 📁 Files

```
06-intrusion-detection/
├── intrusion_detection.py      # Main IDS script
├── network_traffic.csv         # Simulated traffic dataset
├── ids_dashboard.png           # Security dashboard
└── README.md
```

## 🚀 How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python intrusion_detection.py
```

## 🔴 Real-Time Detection Output

```
🚨 ALERT | Connection: DoS Attack      | Risk: 98.2%
✅ SAFE  | Connection: Normal           | Risk: 2.1%
🚨 ALERT | Connection: R2L Attack      | Risk: 87.4%
```

## 👩‍💻 Author

**hackeringgirl** — Built as part of my Data Analytics & Cybersecurity portfolio

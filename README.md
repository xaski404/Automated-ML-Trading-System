Automated ML Trading System
This repository contains a modular deep learning pipeline designed for training and evaluating automated trading strategies. The project emphasizes reproducibility, quantitative validation, and production-ready architecture, directly addressing the technical requirements of building reliable financial models.  

🚀 Key Features

Modular Infrastructure: Clean separation between data processing, model architectures, and evaluation metrics, following professional software engineering standards.  


Deep Learning Models: Implementations of LSTM and Transformer architectures in PyTorch for financial time-series forecasting.  


Robust Backtesting Engine: A dedicated module to simulate trading strategies on historical data, calculating critical metrics such as Sharpe Ratio, Total Return, and Maximum Drawdown.  


Data Engineering Pipeline: Automated data fetching via yfinance with a preprocessing layer for technical indicator generation and data normalization.  


Reproducibility Framework: Centralized configuration management using YAML files to ensure consistent experiment tracking and result validation.  

🛠️ Tech Stack

Core: Python (Production-quality, PEP8 compliant)   


Deep Learning: PyTorch   


Data Analysis: Pandas, NumPy   

Data Source: yfinance API

Version Control: Git

📂 Project Structure
Plaintext
├── data/           # Historical data storage and cache
├── src/
│   ├── data/       # Data fetching and preprocessing logic
│   ├── models/     # PyTorch model definitions (LSTM/Transformer)
│   ├── evaluation/ # Backtesting engine and quantitative metrics
│   └── config.py   # Configuration loader
├── config.yaml     # Global hyperparameters and simulation settings
└── main.py         # Main entry point for training and evaluation
📈 Quantitative Validation
The system evaluates model performance not just by loss/accuracy, but through financial metrics essential for automated trading:  

Sharpe Ratio: To measure risk-adjusted returns.

Max Drawdown: To evaluate the maximum observed loss from a peak.

Total Return: To compare strategy performance against "Buy & Hold".

⚙️ Installation & Usage
Install dependencies:

Bash
pip install -r requirements.txt
Configure hyperparameters: Edit config.yaml to set the model type, learning rate, and backtesting initial capital.

Run the pipeline:

Bash
python main.py

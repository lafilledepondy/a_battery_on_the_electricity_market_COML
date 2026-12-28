# A Battery on the Electricity Market

## Overview

## Quick Start

### Requirements

- Python 3.1+

### Installation

```bash
# Clone the repository
git clone https://github.com/lafilledepondy/a_battery_on_the_electricity_market_COML.git

cd a_battery_on_the_electricity_market_COML

# Create virtual environment
python3 -m venv venv
source venv/bin/activate # on Linux
# venv\Scripts\activate # on Windows

# Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Usage

```bash
TODO

# to run the tests
python3 -m pytest tests/test_data_loader.py -v

# to run all the tests
python3 -m pytest tests/ -v
```

## Project Structure

```text
a_battery_on_the_electricity_market_COML/
│
├── README.md
├── requirements.txt
├── (.gitignore, ...)
│
├── src/
│   ├── battery_LP.py
│   ├── battery_solver.py
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── price_prediction_model.py
│   ├── loss_functions.py
│   └── utils.py
│
├── scripts/
│   ├── create_dataset_toy.py
│   ├── create_dataset.py
│   ├── create_summary.py
│   └── run_experiments.py
│
├── tests/
│   ├── test_battery_LP.py
│   ├── test_battery_solver.py
│   ├── test_data_loader.py
│   ├── test_evaluation.py
│   └── test_spo_plus_loss.py
│
├── data/
│   └── ...
│
├── results/
│   └── ...
│
└── report/
    └── ...
```

_Note: Use marimo for `.py` files in`scripts/`_

## Purpose of Each File

| File                        | Main purpose                                                                                       |
| --------------------------- | -------------------------------------------------------------------------------------------------- |
| `battery_LP.py`             | Defines the battery optimization problem: decision variables, objective function, and constraints. |
| `battery_solver.py`         | Solves the battery linear program using the predicted electricity prices.                          |
| `data_loader.py`            | Loads and prepares historical electricity prices and input features.                               |
| `evaluation.py`             | Evaluates predictions and decisions using metrics such as profit, regret, and prediction error.    |
| `price_prediction_model.py` | Implements the machine learning model that predicts future electricity prices.                     |
| `loss_functions.py`         | Implements decision-focused loss functions: SPO+ loss and Fenchel-Young loss.                      |
| `utils.py`                  | Contains shared helper functions used across the project.                                          |
| `create_dataset_toy.py`     | Creates the toy dataset. (the example given in the Exercice Sheet 2 Exercice 7)                    |
| `create_dataset.py`         | Creates the dataset.                                                                               |
| `create_summary.py`         | Collects experiment results and generates summary tables and figures.                              |
| `run_experiments.py`        | Runs the training and experimental pipeline and compares different methods.                        |
| `test_*.py`                 | Contains unit tests for the corresponding module.                                                  |

## Workflow

_NOTE: use mermaid to preview in your code editor._

```mermaid
flowchart TD
    A["Historical data: context x + true prices π"]
    A --> B["Price prediction model φw(x)"]

    B --> C["PTO: train with MSE"]
    B --> D["DFL: train with SPO+ or Fenchel-Young"]

    C --> E["Trained PTO model"]
    D --> F["Battery LP + DFL gradient (SPO+ / Fenchel-Young)"]
    F --> G["Update model parameters"]
    G --> D
    G --> H["Trained DFL model"]

    E --> I["Predict next-day prices"]
    H --> I

    I --> J["Battery optimization LP"]
    J --> K["Charge / discharge decisions"]
    K --> L["Evaluate profit and regret"]
```

## Documentation

## License

MIT License - see [LICENSE](LICENSE) for details

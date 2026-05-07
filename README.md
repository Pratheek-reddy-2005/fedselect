# FedSelect: Personalized Federated Learning

A Flower-based implementation of FedSelect for personalized federated learning (Category 5: Personalization).

## Group Information
- **Category**: Cat. 5 – Personalization
- **Paper**: FedSelect: Customized Selection of Parameters for Fine-Tuning during Personalized Federated Learning

## Project Structure
```
fedselect/
├── src/
│   ├── client.py           # FedAvg client implementation
│   ├── fedselect_client.py # FedSelect client with GradSelect algorithm
│   ├── server.py           # FedAvg and FedSelect server strategies
│   ├── model.py            # ResNet18 model for CIFAR-10
│   ├── data.py             # Data loading and Dirichlet partitioning
│   ├── run_experiment.py   # Main experiment runner
│   └── utils.py            # Plotting and metrics utilities
├── results/                # Saved metrics and plots
├── requirements.txt        # Dependencies
└── README.md
```

## Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/Pratheek-reddy-2005/fedselect.git
cd fedselect
```

### 2. Create virtual environment
```bash
python3 -m venv env
source env/bin/activate  # On Windows: env\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run experiments
```bash
cd src
python run_experiment.py --dataset cifar10 --num_clients 10 --num_rounds 50 --alpha 0.5
```

## Command Line Arguments
| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | mnist | Dataset: mnist, fmnist, cifar10 |
| `--num_clients` | 10 | Number of clients |
| `--num_rounds` | 20 | Number of FL rounds |
| `--local_epochs` | 5 | Local training epochs per round |
| `--batch_size` | 32 | Training batch size |
| `--lr` | 0.01 | Learning rate |
| `--momentum` | 0.9 | SGD momentum |
| `--alpha` | 0.5 | Dirichlet alpha for non-IID partitioning |
| `--fraction_fit` | 0.5 | Fraction of clients per round (50%) |
| `--pers_rate` | 0.05 | FedSelect personalization rate (p) |
| `--pers_limit` | 0.30 | Max personalization limit |
| `--device` | cpu | Device: cpu, mps, cuda |

## Experimental Settings (As per course requirements)

| Setting | Value |
|---------|-------|
| Framework | Flower (flwr) |
| Baseline | FedAvg |
| Client Fraction | 0.5 (50%) |
| Local Epochs | 5 |
| Batch Size | 32 |
| Optimizer | SGD (momentum=0.9) |
| Learning Rate | 0.01 |
| Loss Function | Cross-Entropy |
| Dirichlet α | {0.01, 0.1, 0.5, 1.0, IID} |
| Seed | 42 |

## Cat. 5 Personalization Metrics
- **Global Test Accuracy**: Accuracy on held-out global test set
- **Per-client Personalized Accuracy**: Accuracy on client's local data
- **Global vs Local Accuracy Tradeoff**: Comparison plot

## Results
Results are saved to `results/` directory:
- `accuracy_vs_rounds_{tag}.png` - Global accuracy over rounds
- `loss_vs_rounds_{tag}.png` - Loss over rounds
- `per_client_accuracy_{tag}.png` - Per-client accuracy distribution
- `global_vs_local_{tag}.png` - Global vs Local accuracy tradeoff
- `results_table_{tag}.csv` - Summary table

## YouTube Video
[Add YouTube video link here]

## Plagiarism & AI Report
- Plagiarism: ≤14%
- AI Content: <5%

## References
1. McMahan et al., "Communication-Efficient Learning of Deep Networks from Decentralized Data" (FedAvg)
2. FedSelect Paper (Personalized Federated Learning)

## License
MIT License

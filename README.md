Graph-Constrained Evolutionary Multi-Agent Reasoning – Reproducibility Package
This package accompanies the manuscript  
“Evolutionary Optimization of Graph-Constrained Multi-Agent Architectures for Reproducible LLM Reasoning”.
Contents
```
reproducibility/
├── configs/
│   └── experiment_config.json          # All hyperparameters, seeds, dataset splits
├── src/
│   ├── encoding.py                     # Individual representation (programs + roles + graph)
│   ├── operators.py                    # Selection, crossover, mutation, elitism
│   ├── fitness.py                      # Multi-objective fitness (acc, cost, latency, stability)
│   ├── evolution.py                    # Main evolutionary loop
│   └── evaluate.py                     # Evaluation interface (stub + real LLM hook)
├── scripts/
│   └── run_experiment.py               # Entry-point script
├── data/                               # (place dataset files here)
└── README.md
```
Quick Start
```bash
cd reproducibility
python scripts/run_experiment.py --config configs/experiment_config.json --seed 42
```
Key Configuration (experiment_config.json)
Parameter	         Value
Population size	  20
Max generations	  50
Mutation probability	0.15
Tournament size	  3
Elitism rate	  5 %
Fitness weights	  0.45 / 0.25 / 0.15 / 0.15 (Acc / Cost / Lat / Stab)
Model	  gpt-4o-mini
Temperature / top-p	  0.2 / 0.95
Independent runs	  10 (seeds listed in config)
Max LLM calls / run	  8000


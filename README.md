# Transformer Perspective

This repository contains two sets of experiments on attention and Gaussian process prediction. Both use R and C++. LLMs were used to help prepare these files.

| Experiment | Comparison | Setup and instructions |
| --- | --- | --- |
| Language modeling on OpenWebText | Softmax and PPGP attention with learned absolute positions, ALiBi, or RoPE | [OpenWebText guide](OpenWebText_GPT_softmax_ppgp/README.md) |
| Function prediction on Branin, DetPep, and Park | Four multi-head softmax attention models, RobustGaSP, and TabPFN v2 | [Function prediction guide](functions_pred/README.md) |

## Running the experiments

Follow the setup instructions in the relevant guide first. Run each script from its own project directory so that it can find its source files and data.

### Language modeling

```sh
cd OpenWebText_GPT_softmax_ppgp
Rscript run_experiment_openwebtext.R
```

### Function prediction

```sh
cd functions_pred
Rscript run_experiments_functions_pred.R
```

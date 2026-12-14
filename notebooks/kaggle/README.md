# Kaggle notebooks

These notebooks trained and tested the models on Kaggle's free Tesla T4 GPUs. They are kept as they ran, without cell outputs, and are excluded from linting. The results are in [results/evaluation](../../results/evaluation/).

| Notebook | What it ran | Data split scored |
|---|---|---|
| [landlens_group1.ipynb](landlens_group1.ipynb) | GPU check and the two baselines on all training data | Validation |
| [landlens_group3.ipynb](landlens_group3.ipynb) | Six ResNet-18 runs trained from scratch | Validation |
| [landlens_group4.ipynb](landlens_group4.ipynb) | Two learning-rate checks | Validation |
| [landlens_final_test.ipynb](landlens_final_test.ipynb) | The single evaluation of the final model | Test |

Group 2 trained the other ten models of the study. Its notebook is not included here, but its results are part of [experiments.csv](../../results/evaluation/experiments.csv).

The notebooks restore earlier results from private Kaggle datasets, so they do not run as they are. To repeat the experiments, use the commands in the [main README](../../README.md).

# TensorBoard logs

Original event files of all 22 runs: `kaggle/` holds the 20 experiment runs and `vertex_ai/` the 2 cloud runs. They contain training and **validation** metrics per epoch, and no test results.

Open the dashboard from the repository root, then go to http://localhost:6006:

```powershell
uv run --with "setuptools<81" tensorboard --logdir results/tensorboard
```

TensorBoard 2.19 needs a module that newer `setuptools` versions no longer include. The `--with` option adds an older version for this command only.

**Try this:** type `frac-100` in the run filter and `val/` in the tag filter to compare the runs that used all the data.

## Experiments
The final model and SmallCNN, both with augmentation and 100% of the data:

![Experiments in TensorBoard](tensorboard_experiments.png)

## Vertex AI runs
![Vertex AI runs in TensorBoard](tensorboard_vertex_ai.png)

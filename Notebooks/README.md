# Notebooks

**In short:** notebooks to read and present. They show results with charts; the code that does the work is in
the part folders (`DR_Classification/`, `Quality_Gate/`, ...).

| Notebook | What it shows |
|---|---|
| `DR_Training.ipynb` | How the final grading model was trained: the recipe, learning curves of the 5 cross-validation folds, the score of each fold, the confusion matrix, and the final model trained on all data. |
| `DR_Testing.ipynb` | The one-time test on APTOS, IDRiD and EyePACS: main results with 95% confidence intervals, the two referral flags, confusion matrices, and v1 vs v2. |
| `colab_final_model.ipynb` | The Colab run that trained the final model (the Kaggle GPU queue was stuck). |
| `exploration/` | The team's first notebooks: data audit, preprocessing, first EfficientNet experiments. |

`DR_Training.ipynb` and `DR_Testing.ipynb` read only small number files in `results/` (no images), so they run on
any laptop in seconds: open them in VS Code or Jupyter and choose "Run All". The charts are already saved inside, so
they can also be read directly on GitHub. `results/export_results.py` rebuilt those files from the Kaggle run
outputs. Nothing is trained or tested again.

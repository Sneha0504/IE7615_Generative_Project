## Notebook quick start

1. To inspect the completed run, open **Milestone_3-new.ipynb** in Jupyter or on GitHub. The saved tables and image outputs are already visible. [GitHub notebook](https://github.com/Sneha0504/IE7615_Generative_Project/blob/main/Milestone_3-new.ipynb)
2. To replay in **Google Colab**, open the notebook and select a GPU runtime. In Google Drive, extract `Milestone3_experiment.zip` into `MyDrive/IE7615_Generative/Milestone3/` and copy the supplied `experiment/results/` folder alongside the extracted `artifacts/`. Leave `REUSE_RESULTS=True` and `RECOMPUTE_METRICS=False`. Choose **Runtime → Run all** and authorize your Drive mount. Results appear in `results/20261104_014733/`.
3. For **local Jupyter**, use Python 3.11, install the packages in [requirements.txt](requirements.txt) and JupyterLab. Extract the archive in `experiment/`. Place a working copy of the notebook in that directory and name that copy `Milestone_3.ipynb`. Open it there and select **Restart Kernel and Run All Cells**. The notebook uses this filename to find the local project root.
4. For a fresh experiment, choose a new `RUN_NAME` in the first cell and run all cells with GPU acceleration. The notebook downloads missing data and base weights. To rescore existing images, keep the original run name and set `RECOMPUTE_METRICS=True` in a working copy.


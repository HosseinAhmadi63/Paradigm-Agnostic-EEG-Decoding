# PyCharm setup

1. Open the repository root, not the `src` directory.
2. Create a Python 3.11 virtual environment under `.venv`.
3. In the PyCharm terminal, run:

   ```bash
   python -m pip install --upgrade pip
   pip install -e ".[full]"
   ```

4. Confirm that `src/paeeg` is recognized as the installed package. If needed, right-click `src` and select **Mark Directory as → Sources Root**.
5. Create run configurations with the repository root as the working directory.

Suggested configurations:

| Name | Script | Example parameters |
|---|---|---|
| Cache dataset | `scripts/cache_data.py` | `--dataset Lee2019_MI` |
| Extract features | `scripts/extract_features.py` | `--dataset Lee2019_MI` |
| Run classical pipelines | `scripts/run_classical.py` | `--dataset Lee2019_MI` |
| Run TopoSeqNet | `scripts/run_deep.py` | `--dataset Lee2019_MI --model TopoSeqNet` |
| Run EEGNet | `scripts/run_deep.py` | `--dataset Lee2019_MI --model EEGNet` |
| Run EEG Conformer | `scripts/run_deep.py` | `--dataset Lee2019_MI --model "EEG Conformer"` |
| Generate figures | `scripts/make_figures.py` | no additional parameters after completing the runs |

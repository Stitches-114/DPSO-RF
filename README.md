# DPSO-RF: An Optimization-Based Intelligent Model for Earthquake-Catalog Declustering



## Summary

This repository contains the following:
- `catalogs/` contains the earthquake catalog data used in this study;
- `make_features.py` computes the nearest-neighbor distances and related features for each event in the earthquake catalog, generating the input data required by the model;
- `Declustering.py` loads the pre-trained declustering model, performs classification on the feature data, and outputs a label for each event (background earthquake or aftershock sequence).

## Declustering Model

- `bc_nnd2.joblib`: Pre-trained Random Forest classifier
- `bc_nnd2_scaler.joblib`: StandardScaler fitted during training
- `bc_nnd2_config.json`: Model configuration file, recording the selected feature subset, hyperparameters, and model performance metrics from training

## Dataset

- `Mc≥3_MYEARTH2002-2013.csv`: The original observational dataset, manually labeled, where the `if` column indicates whether each event is a background earthquake (0) or an aftershock sequence (1). (Due to policy reasons, only earthquake catalog data with M ≥ 3 were extracted)


## Reproduction Steps

### Step 1: Generate Features

Open `make_features.py` and replace `input_name` and `output_name` at the top of the file with your actual file names. If you are only reproducing the results of this study, you only need to modify these two file names; the remaining parameters (fractal dimension, weight parameter, completeness magnitude, etc.) do not need to be changed.

The script reads the input file from the `catalogs/` directory by default. If the directory does not exist, it will read from the current directory instead. The same applies to the output file path.

Once modified, simply run:

```
python make_features.py
```

After execution, a CSV file with 13 additional feature columns will be generated.

### Step 2: Declustering Prediction

Open `Declustering.py` and replace the default value of the `--input` argument with the feature file name generated in Step 1, then run directly:

```
python Declustering.py
```

Alternatively, you can specify the input file via command-line arguments without modifying the code:

```
python Declustering.py --input your_feature_file.csv
```

If you need to specify the output file name, use the `--output` argument:

```
python Declustering.py --input your_feature_file.csv --output result.csv
```

If `--output` is not specified, the script will automatically append `_classified` to the input file name as the output file name.

The classification results will be saved as a new CSV file, with a `model_label` column appended to the original data, where 0 indicates a background earthquake and 1 indicates an aftershock.


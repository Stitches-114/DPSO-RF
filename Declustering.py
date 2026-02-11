import argparse
import sys
import time
import json
import numpy as np
import pandas as pd
import joblib


ALL_FEATURE_COLUMNS = [
    'latitude', 'longitude', 'depth', 'magnitude',
    'N+', 'T+', 'R+', 'dm+',
    'T2+', 'R2+', 'dm2+',
    'n_child', 'n_parent'
]

# Default file paths
DEFAULT_MODEL_PATH = 'models/bc_nnd2.joblib'
DEFAULT_SCALER_PATH = 'models/bc_nnd2_scaler.joblib'
DEFAULT_CONFIG_PATH = 'models/bc_nnd2_config.json'


def load_model(model_path, scaler_path, config_path):
    """Load the pre-trained model, scaler, and configuration file."""
    try:
        model = joblib.load(model_path)
        print(f"✓ Model loaded: {model_path}")
    except FileNotFoundError:
        print(f"✗ Model file not found: {model_path}")
        sys.exit(1)

    try:
        scaler = joblib.load(scaler_path)
        print(f"✓ Scaler loaded: {scaler_path}")
    except FileNotFoundError:
        print(f"✗ Scaler file not found: {scaler_path}")
        sys.exit(1)

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        print(f"✓ Config loaded: {config_path}")
    except FileNotFoundError:
        print(f"✗ Config file not found: {config_path}")
        sys.exit(1)

    return model, scaler, config


def validate_input(df, required_columns):
    """Check whether the input data contains all required columns."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        print(f"✗ Input data is missing the following required columns: {missing}")
        print(f"  Columns found in input: {list(df.columns)}")
        sys.exit(1)


def predict(df, model, scaler, all_columns, selected_indices):
    # Extract all features → standardize → select subset
    X = df[all_columns].values
    X_scaled = scaler.transform(X)
    X_selected = X_scaled[:, selected_indices]

    # Predict
    y_pred = model.predict(X_selected)
    return y_pred


def main():
    # noinspection PyTypeChecker
    parser = argparse.ArgumentParser(
        description='DPSO-RF Earthquake Catalog Declustering Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python Declustering.py --input catalog.csv --output catalog_classified.csv
  python Declustering.py --input catalog.csv  # output defaults to catalog_classified.csv
        """
    )
    parser.add_argument('--input', '-i', default='name_of_the_feature_enriched_dataset',
                        help='Input earthquake catalog CSV file path')
    parser.add_argument('--output', '-o', default=None,
                        help='Output classified CSV file path (default: <input>_classified.csv)')
    parser.add_argument('--model', default=DEFAULT_MODEL_PATH,
                        help=f'Model file path (default: {DEFAULT_MODEL_PATH})')
    parser.add_argument('--scaler', default=DEFAULT_SCALER_PATH,
                        help=f'Scaler file path (default: {DEFAULT_SCALER_PATH})')
    parser.add_argument('--config', default=DEFAULT_CONFIG_PATH,
                        help=f'Config file path (default: {DEFAULT_CONFIG_PATH})')

    args = parser.parse_args()
    input_file = args.input
    output_file = args.output
    model_path = args.model
    scaler_path = args.scaler
    config_path = args.config

    # Generate default output path from input filename
    if output_file is None:
        base = input_file.rsplit('.', 1)
        output_file = f"{base[0]}_classified.{base[1]}" if len(base) > 1 else f"{input_file}_classified"

    print("=" * 60)
    print("DPSO-RF Earthquake Catalog Declustering")
    print("=" * 60)

    # Load model + config
    model, scaler, config = load_model(model_path, scaler_path, config_path)

    # Read selected feature indices from config
    selected_indices = config['selected_features']['indices']
    selected_names = config['selected_features']['names']

    # Read data
    print(f"\nReading data: {input_file}")
    df = pd.read_csv(input_file)
    print(f"  Records: {len(df)}")
    print(f"  Features used ({len(selected_names)}): {selected_names}")

    # Validate input columns
    validate_input(df, ALL_FEATURE_COLUMNS)

    # Predict
    print(f"\nRunning classification...")
    start_time = time.time()
    y_pred = predict(df, model, scaler, ALL_FEATURE_COLUMNS, selected_indices)
    elapsed = time.time() - start_time

    # Save results
    df_result = df.copy()
    df_result['model_label'] = y_pred
    df_result.to_csv(output_file, index=False)

    # Print summary
    n_bg = int(np.sum(y_pred == 0))
    n_as = int(np.sum(y_pred == 1))
    print(f"\n{'=' * 60}")
    print(f"Classification complete! Time elapsed: {elapsed:.3f}s")
    print(f"  Total records:      {len(y_pred)}")
    print(f"  Background (0):     {n_bg} ({n_bg / len(y_pred) * 100:.1f}%)")
    print(f"  Aftershock (1):     {n_as} ({n_as / len(y_pred) * 100:.1f}%)")
    print(f"\n✓ Results saved to: {output_file}")
    print(f"  New column 'model_label': 0=background, 1=aftershock")
    print("=" * 60)


if __name__ == "__main__":
    main()


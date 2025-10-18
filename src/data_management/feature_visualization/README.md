# Feature Visualization

Interactive, dark-themed dashboards generated directly from PostgreSQL tables.

## Usage

Generate all dashboards and an index page:

```
python -m src.data_management.visualize_features --category all
```

Generate a single category:

```
python -m src.data_management.visualize_features --category plie
python -m src.data_management.visualize_features --category rpn
python -m src.data_management.visualize_features --category binning
python -m src.data_management.visualize_features --category dominance
python -m src.data_management.visualize_features --category signals
python -m src.data_management.visualize_features --category advanced
```

## Output

HTML files are written to:

```
src/data_management/feature_visualization/visualization_outputs/
```

An `index.html` is generated to navigate between pages.

Each feature column has its own panel composed of:
- Full historical time series with 7D rolling mean overlay
- Histogram (density) and box plot
- Stats tiles (min, max, mean, std, count)

All pages use a consistent dark palette, with unified hover and range selectors.

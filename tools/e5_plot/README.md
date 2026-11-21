# E5 reconstruction figure

This separate plotting environment reads only the eight-arm aggregate JSON in
`reports/e5_reconstruction_20261121.json`. It does not import the training package,
load trajectories or checkpoints, or alter the root training dependencies.

From the authoritative repository root:

```sh
uv sync --frozen --directory tools/e5_plot
uv run --frozen --directory tools/e5_plot python plot.py
```

The figure is exported as PNG, SVG and PDF. The x-axis is actual SFT target token
length including EOS, not compressed bits or total training compute. The y-axis
is native-point Haversine GPS RMSE. True route and per-block point counts are
supplied to the frozen decoder. Overlapping measured points are labeled jointly;
they are not independent seeds. No significance threshold or cross-seed error bar
is inferred from these results.

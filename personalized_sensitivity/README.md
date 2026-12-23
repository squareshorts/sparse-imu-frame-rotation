# Person-specific orientation sensitivity of gait estimates

Supplementary computational materials for the analysis of numerical rotations of measured and virtual IMU signals. No manuscript or protected raw recordings is included. The data sources, existing virtual representation and preprocessing are unchanged from the parent commit 00ba77f082f6c790af204b5311c95a8ad1fda81b.

## Reproduce

Run commands from this directory (`personalized_sensitivity/` in the repository). Install Python dependencies listed in requirements.txt. Fetch the original public Stanford example HDF5 at https://github.com/StanfordMIMI/SSL_IMU/blob/main/example_usage/Camargo_levelground.h5; use the file named Camargo_levelground.h5. SHA-256: c5faa8b545127176765b53f88d5551a10721beea760d3893f263a42154656b0a. Prepare from the benchmark file, not from the entire Camargo acquisition:

```bash
python ../analysis_code/strengthening/camargo_external/prepare_camargo_external.py --input Camargo_levelground.h5 --outdir .
python coordinate_analysis.py
python virtual_decomposition.py
python revision_checks.py
python own_focal.py
python check_sample_overlap.py
```

The first three analyses write to final/. The two checks write CSVs in the working directory. The tracked results/ directory contains aggregate tables only. Participant-level derived tables are generated locally by the analyses and are not included in this public directory. Run python make_figure_tables.py after coordinate_analysis.py to plot the regenerated participant and summary tables in final/. The packaged map script uses a deterministic seed and fixed participant folds; bootstrap intervals are conditional on fitted models. Full virtual raw-to-derived reconstruction is not claimed. The existing virtual input is checked by SHA-256 in run.py.

Physical input: Camargo et al. 2021, DOI 10.1016/j.jbiomech.2021.110320, via Stanford SSL_IMU benchmark. Virtual input: Van Criekinge et al. 2023, DOI 10.1038/s41597-023-02767-y, derived input in the parent repository. See ../DATA_LICENSE.md and ../DATA_PROVENANCE.md.

The code historically names the first two knee outcomes stance/swing. They are maxima from normalized 0–50% and 55–100% of the cycle, respectively, not actual toe-off-delimited intervals. Late phases can be drawn from the preceding cycle within the source window. Sensitivity measures how predictions change under imposed coordinate rotations, and does not establish loss of accuracy, physical remount robustness or a clinical calibration rule. The focal-cycle and raw-sample checks document the scope of the analysis.

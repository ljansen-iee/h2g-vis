# h2g-a Repository

## Setting Up the Environment

1. Navigate to the `h2g-a` directory.
2. Run the following command to create the environment:
    ```bash
    conda env create --file environment.yaml
    ```
3. Activate the environment using:
    ```bash
    conda activate pypsa-earth
    ```

To execute the entire workflow, use:
```bash
snakemake -j 1 all
```

## Functionality Overview and Instructions

This repository provides multiple functionalities organized into distinct work packages:

### Africa Hydrogen Analysis

To prepare the necessary data for the `africa_hydrogen_analysis.ipynb` notebook, run:
```bash
snakemake -j 1 retrieve_h2_networks
```
Afterward, open the notebook to explore the visualizations.

### Post-Processing Results

#### Preserved pre-parallel implementation

The original standalone processing logic is retained in
[scripts/make_stats_dicts_legacy.py](scripts/make_stats_dicts_legacy.py), including
the commented experiment combinations, capital-cost check, prepared-price export,
and interactive plot. Edit its `output_suffix`, `query`, and `run_names` as before;
run `python scripts/make_stats_dicts_legacy.py` from the repository root.
It uses the original helpers and does not depend on the new pipeline module or YAML.
Formatting and explanatory comments have been condensed; the processing behavior
is retained. It writes the same summary folders, so do not run it alongside the
parallel workflow with the same suffix.

The original orchestration is also retained in [Snakefile.legacy](Snakefile.legacy),
pointing to the legacy script. Select it with `snakemake --snakefile Snakefile.legacy`.
Its download rules retain their original behavior and can replace local configs;
prefer the standalone legacy script when your inputs already exist.

#### Parallel implementation

The post-processing workflow loads each solved network in a **separate job**, extracts
all statistics once, and merges the small results into the existing 21 summary CSVs.
It does not run power-system optimization.

Run from the repository root, in an environment containing Snakemake and PyPSA:

```bash
snakemake --cores 4 prepare_postprocessing
```

This permits up to four independent network jobs at once. Each requests one CPU and
4 GB of memory by default. To bound total scheduled memory as well, add
`--resources mem_mb=16000`. More jobs are not necessarily faster on shared storage.

Settings live in [workflow/postprocessing.yaml](workflow/postprocessing.yaml):

- `query`: the same pandas scenario filter previously hard-coded in the script.
- `output_suffix`: defaults to `3H`; summaries go to the corresponding existing
    summary-folder naming convention.
- `run_names`: optional country/year subset; defaults to all 26 runs.
- `config_dir`, `summary_dir`, `cache_dir`: optional path overrides.
- `mem_mb`, `runtime`: per-network resources; runtime is in minutes.
- `python_executable`: optional interpreter override; otherwise jobs use Snakemake's
    Python interpreter. Use the same PyPSA/pandas versions across all workers.
- `download_inputs`: defaults to **false**, so existing local networks/configs are
    never replaced by a download. Set true only for a fresh checkout. Discovery is a
    checkpoint and waits for downloads before enumerating network jobs.

For example, save a separate YAML configuration with the following content and pass
its path with `--configfile`:

```yaml
postprocessing:
    run_names: [H2G_A_CD_2035, H2G_A_NA_2035]
    output_suffix: local_test
    query: "clusters == '10' and discountrate == 0.1046 and sopts == '3H'"
```

An initial dry-run shows discovery and merge; the extraction jobs are expanded after
the discovery checkpoint actually runs. Network logs, benchmark tables, the manifest,
and cached per-network pickles are kept under the configured cache directory.
Pickles are trusted internal artifacts, not an interchange format for external data.

Only the merge writes the final CSVs. The 12-level index, rounding, units, Namibia's
`NA` country code, and empty tables remain compatible with the visualization app.
The source-file inventory now uses portable project-relative paths where possible;
row ordering is deterministic rather than dependent on filesystem enumeration.
Interactive plotting is no longer part of batch execution.

#### H2 Electrolysis full-load-hours LaTeX tables

Once the four suffix summaries are available, generate a LaTeX fragment containing
one table each for `3H`, `main`, `export_store`, and `wacc`:

```bash
python scripts/export_h2_flh_latex.py
```

The exporter reads each suffix's `full_load_hours_dict_H2.csv`, selects the
`H2 Electrolysis` value from the rows with minimum and maximum `h2export` for each
country and year, and writes
`results/h2_electrolysis_full_load_hours.tex`. The tables include the exact export
volumes in their headings and follow country ordering/names from `plot_summary.yaml`.
The output is ignored with other generated `results/` files. Include it with
`\input{results/h2_electrolysis_full_load_hours.tex}` and load `booktabs` in the
document preamble. The script validates all four input summaries before writing, so
it fails rather than producing a partial fragment if a summary is missing or
incomplete.

If the `export_store` summary is missing, regenerate it using the existing
`prepare_postprocessing` target and a separate YAML configuration; do not change the
active shared config. For example, use the following settings and pass that YAML via
`--configfile`:

```yaml
postprocessing:
    run_name_prefix: scenarios_H2G
    output_suffix: export_store
    query: "clusters == '11' and sopts == '1H'"
    plot_config: plot_summary.yaml
    download_inputs: false
```

Unchanged runs do no work. Modified network inputs invalidate their extraction job;
changed extraction code invalidates dependent jobs. Failed imports or capital-cost
validation fail the job instead of silently publishing incomplete summaries. After
fixing the cause, rerun the same target to resume. Snakemake can leave a completed
summary untouched if an intermediate is manually removed; explicitly target the
missing pickle together with `prepare_postprocessing` to reconstruct that cache.
Rediscovery after changing the query, run configs, or set of available files rewrites
the shared manifest and conservatively invalidates all selected extraction jobs.
Use distinct suffixes (or distinct cache **and** summary directories) for independent
experiments. Do not run serial processing and Snakemake concurrently against the
same cache/output directories.

The sequential entry point remains available and reads the same configuration:

```bash
python scripts/make_stats_dicts.py
```

For an alternate YAML, put `--config PATH` before the optional `serial` subcommand.
Serial mode recomputes all selected networks; use Snakemake for incremental execution.
Serial mode requires already-downloaded inputs; `download_inputs` is a Snakemake-only
setting.

#### Cluster execution

The repository environment currently pins **Snakemake 7**. Its legacy cluster interface
can submit the same per-network jobs to SLURM from a Linux cluster login/controller node:

```bash
snakemake --jobs 20 --local-cores 1 --latency-wait 60 \
    --cluster "sbatch --parsable --cpus-per-task={threads} --mem={resources.mem_mb}M --time={resources.runtime}" \
    prepare_postprocessing
```

Add the site's account and partition flags to the submission string. Activate an
environment accessible on compute nodes and ensure the project, inputs, and outputs
are visible at the same paths on every node. Discovery and merging run locally on
the controller; only extraction is distributed. The controller must remain running.

For **Snakemake >=8.11**, use a separate/upgraded environment with
`snakemake-executor-plugin-slurm`, then use the optional
[profiles/slurm/config.yaml](profiles/slurm/config.yaml):

```bash
snakemake --profile profiles/slurm --local-cores 1 prepare_postprocessing
```

Configure the site's `slurm_account` and `slurm_partition` in that profile first.
Do not install the modern executor plugin into the pinned Snakemake 7 environment.
Start with modest concurrency and tune memory/runtime using representative jobs;
some Windows runners cannot collect benchmark CPU/memory data, although wall time
is still recorded. Cluster submission must be tested on the actual cluster.

## ⚠️ Handling Download Errors

The current framework for downloading network files is still under development and may encounter connection or permission issues. If you experience such problems, you can manually download the required files using the instructions below. Once placed correctly, the rest of the Snakemake workflow should function as expected. 

If you're familiar with Snakemake, you may also refer to the Snakefile for a deeper understanding of the workflow and file dependencies.

### ✅ Solved Hydrogen Networks

1. Download the `solved_h2.zip` file from this [link](https://zenodo.org/records/16945007).
2. Extract the contents.
3. Move the extracted `solved_h2` folder into the `networks/` directory.  
    *(If the `networks/` directory does not exist, you may need to create it.)*

### ✅ Post-Processing Results Networks

1. Download the `.zip` file from this [link](https://zenodo.org/records/17129490).
2. Extract the contents.
3. Move the extracted `AP2_pypsa_earth_results` folder into the `results/` directory.
    *(If the `results/` directory does not exist, you may need to create it.)*

## Results - Dashboard

The results are available via the following dashboard:

https://websites.fraunhofer.de/h2export/

To run the dashboard on your local machine, open the terminal in the repository. Make sure you have a Streamlit-compatible environment.
If you're working within the pypsa-earth environment, you'll need to install two additional packages first:
```bash
pip install streamlit
```
```bash
pip install pyaml
```

Then, launch the dashboard with:
```bash
streamlit run app.py
```
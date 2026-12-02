import sys

sys.path.insert(0, str(Path(workflow.basedir) / "scripts"))
from stats_pipeline import SUMMARY_FILES, config_paths, load_settings, network_directories, read_manifest, write_manifest

SETTINGS = load_settings(config)
CACHE = SETTINGS["cache_dir"]
SUMMARY = SETTINGS["summary_dir"]
PYTHON = SETTINGS.get("python_executable", sys.executable).replace("\\", "/")
CODE = ["scripts/make_stats_dicts.py", "scripts/stats_pipeline.py", "scripts/plot_helpers.py"]


def discovery_inputs(wildcards):
    if SETTINGS["download_inputs"]:
        return [".AP2_results_done", "configs"]
    # Directory mtimes detect additions/removals; extraction also depends
    # directly on each network, so content changes invalidate that job.
    return config_paths(SETTINGS) + network_directories(SETTINGS)


checkpoint discover_postprocessing:
    input:
        discovery_inputs,
        code="scripts/stats_pipeline.py"
    output:
        manifest=CACHE + "/manifest.json"
    params:
        settings=SETTINGS
    run:
        write_manifest(SETTINGS, output.manifest)


def manifest_path(wildcards):
    return checkpoints.discover_postprocessing.get().output.manifest


def network_input(wildcards):
    manifest = read_manifest(manifest_path(wildcards))
    return next(record["file"] for record in manifest["networks"] if record["job_id"] == wildcards.job_id)


def extraction_outputs(wildcards):
    manifest = read_manifest(manifest_path(wildcards))
    return [CACHE + "/networks/" + record["job_id"] + ".pkl" for record in manifest["networks"]]


rule extract_network_statistics:
    input:
        network=network_input,
        manifest=manifest_path,
        code=CODE
    output:
        result=CACHE + "/networks/{job_id}.pkl"
    log:
        CACHE + "/logs/{job_id}.log"
    benchmark:
        CACHE + "/benchmarks/{job_id}.tsv"
    threads: 1
    resources:
        mem_mb=SETTINGS["mem_mb"],
        runtime=SETTINGS["runtime"]
    shell:
        "{PYTHON:q} scripts/make_stats_dicts.py extract --manifest {input.manifest:q} "
        "--job-id {wildcards.job_id:q} --output {output.result:q} > {log:q} 2>&1"


rule prepare_postprocessing:
    input:
        results=extraction_outputs,
        manifest=manifest_path,
        plot_config=SETTINGS["plot_config"],
        code=CODE
    output:
        summaries=[SUMMARY + "/" + name for name in SUMMARY_FILES]
    log:
        CACHE + "/merge.log"
    threads: 1
    resources:
        mem_mb=2048,
        runtime=10
    shell:
        "{PYTHON:q} scripts/make_stats_dicts.py merge --manifest {input.manifest:q} "
        "--inputs {input.results:q} > {log:q} 2>&1"


localrules: discover_postprocessing, prepare_postprocessing
"""CLI for serial processing and Snakemake's independent extraction jobs."""

import argparse
from pathlib import Path

import yaml

from stats_pipeline import extract_to_file, load_settings, merge_statistics, write_manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="workflow/postprocessing.yaml", help="Workflow YAML (serial mode)")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("serial", help="Extract all selected networks sequentially (default)")
    extract = commands.add_parser("extract", help="Extract one manifest network")
    extract.add_argument("--manifest", required=True)
    extract.add_argument("--job-id", required=True)
    extract.add_argument("--output", required=True)
    merge = commands.add_parser("merge", help="Merge all manifest results")
    merge.add_argument("--manifest", required=True)
    merge.add_argument("--inputs", nargs="+", required=True)
    args = parser.parse_args()
    if args.command == "extract":
        extract_to_file(args.manifest, args.job_id, args.output)
    elif args.command == "merge":
        merge_statistics(args.manifest, args.inputs)
    else:
        settings = load_settings(yaml.safe_load(Path(args.config).read_text()))
        manifest_path = Path(settings["cache_dir"]) / "manifest.json"
        manifest = write_manifest(settings, manifest_path)
        outputs = []
        for record in manifest["networks"]:
            output = Path(settings["cache_dir"]) / "networks" / f"{record['job_id']}.pkl"
            extract_to_file(manifest_path, record["job_id"], output)
            outputs.append(output)
        merge_statistics(manifest_path, outputs)

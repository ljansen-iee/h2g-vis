"""Independent extraction and deterministic summaries of solved networks.

Intermediate pickles are private workflow artifacts; never load untrusted pickles.
"""

import hashlib
import json
import pickle
import re
from itertools import product
from pathlib import Path

import pandas as pd
import yaml

from plot_helpers import INDEX_COLS, prepare_dataframe, set_scen_col_H2G, to_csv_nafix

COUNTRIES = ["CD", "DZ", "EG", "ET", "GH", "KE", "MA", "MR", "NA", "NG", "TN", "TZ", "ZA"]
BALANCES = ["AC", "H2", "oil", "gas", "co2 stored", "co2", "biogas", "H2O", "H2O_desalinated", "solid biomass"]
TABLE_NAMES = (
    [f"balance_dict_{carrier}" for carrier in BALANCES]
    + ["optimal_capacity_dict_AC", "optimal_capacity_dict_H2", "full_load_hours_dict_H2",
       "costs_dict_capex", "costs_dict_opex",
       "load_shedding_load_shedding", "stores", "marginal_prices", "gwkm_dict_AC", "gwkm_dict_H2 pipeline"]
)
SUMMARY_FILES = [f"{name}.csv" for name in TABLE_NAMES] + ["nc_files.csv", "marginal_prices_prepared.csv"]
SCHEMA_VERSION = 2


def load_settings(config):
    """Normalize configuration for both CLI and Snakemake."""
    settings = {
        "run_name_prefix": "scenarios_H2G", "output_suffix": "3H",
        "query": "clusters == '10' and discountrate == 0.1046 and sopts == '3H'",
        "plot_config": "plot_summary.yaml", "download_inputs": False,
        "mem_mb": 4096, "runtime": 30,
    }
    settings.update(config.get("postprocessing", {}))
    prefix = settings["run_name_prefix"]
    settings.setdefault("run_names", [f"H2G_A_{country}_{year}" for year, country in product([2035, 2050], COUNTRIES)])
    settings.setdefault("config_dir", f"configs/{prefix}")
    settings.setdefault("summary_dir", f"results/{prefix}_summary_{settings['output_suffix']}")
    settings.setdefault("cache_dir", f"results/.postprocessing/{settings['output_suffix']}")
    if not settings["run_names"]:
        raise ValueError("postprocessing.run_names must not be empty")
    return settings


def extract_wildcards_from_filename(filename):
    pattern = (
        r"elec_s([a-zA-Z0-9]*)_([0-9]+(?:m|flex)?|all|min)_"
        r"ec_l([vcl](?:[0-9.]+|opt|all)|all)_([^_]*)_([a-zA-Z0-9+\-.]+)_"
        r"(20[2-9][0-9]|2100)_([0-9.]+)_([a-zA-Z0-9+\-.]+)_"
        r"([0-9]+(?:\.[0-9]+)?)export\.nc"
    )
    match = re.fullmatch(pattern, Path(filename).name)
    if not match:
        return None
    simpl, clusters, ll, opts, sopts, year, rate, demand, export = match.groups()
    return dict(simpl=simpl, clusters=clusters, ll=ll, opts=opts, sopts=sopts,
                year=int(year), discountrate=float(rate), demand=demand, h2export=float(export))


def config_paths(settings):
    return [str(Path(settings["config_dir"]) / f"config.{run}.yaml") for run in settings["run_names"]]


def network_directories(settings):
    directories = []
    for run, config_path in zip(settings["run_names"], config_paths(settings)):
        config = yaml.safe_load(Path(config_path).read_text())
        directories.append(str(Path(config["results_dir"]) / run / "postnetworks"))
    return directories


def discover_networks(settings):
    records = []
    for run, config_path, directory in zip(settings["run_names"], config_paths(settings), network_directories(settings)):
        config = yaml.safe_load(Path(config_path).read_text())
        countries = config["countries"]
        if len(countries) != 1:
            raise ValueError(f"Run {run} must have exactly one country: {countries}")
        if not Path(directory).is_dir():
            raise FileNotFoundError(f"Missing network directory: {directory}")
        for path in sorted(Path(directory).glob("*.nc")):
            wildcards = extract_wildcards_from_filename(path.name)
            if path.is_file() and wildcards:
                records.append(dict(run_name_prefix=settings["run_name_prefix"], run_name=run,
                                    country=countries[0], file=path.as_posix(), **wildcards))
    if not records:
        raise ValueError("No matching network filenames found")
    frame = pd.DataFrame(records)
    if settings["query"]:
        frame = frame.query(settings["query"])
    if frame.empty:
        raise ValueError(f"No networks match query: {settings['query']}")
    if frame.duplicated(INDEX_COLS).any():
        raise ValueError("Multiple network files have the same scenario index")
    records = frame.sort_values(INDEX_COLS).to_dict("records")
    for record in records:
        record["job_id"] = hashlib.sha256(record["file"].encode()).hexdigest()[:20]
    return records


def write_manifest(settings, output):
    manifest = dict(schema_version=SCHEMA_VERSION, settings=settings, networks=discover_networks(settings))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def read_manifest(path):
    manifest = json.loads(Path(path).read_text())
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported manifest schema; regenerate discovery")
    return manifest


def calculate_gwkm(n, which="optimal"):
    selection = ["H2 pipeline", "H2 pipeline retrofitted", "gas pipeline", "gas pipeline new", "DC"]
    links = n.links.loc[n.links.carrier.isin(selection)]
    requests = {"optimal": ("p_nom_opt", "s_nom_opt"), "added": ("(p_nom_opt - p_nom)", "(s_nom_opt - s_nom)"),
                "existing": ("p_nom", "s_nom")}
    link_request, line_request = requests[which]
    result = links.eval(f"length*{link_request}").groupby(links.carrier).sum() / 1e3
    result["AC"] = n.lines.eval(f"length*{line_request}").sum() / 1e3
    result.index.name = None
    return result.round(1)


def validate_onwind(n, scenario):
    year, rate = scenario["year"], scenario["discountrate"]
    investment, fom = {2035: (1_065_167.0, 0.012017), 2050: (1_019_137.5, 0.011775)}[year]

    def annuity(lifetime):
        return rate / (1 - (1 + rate) ** (-lifetime)) if rate else 1 / lifetime

    expected = investment * (annuity(30) + fom) + 148_151 * (annuity(40) + 0.02)
    actual = n.generators.loc[n.generators.carrier.eq("onwind"), "capital_cost"]
    if actual.empty or not actual.sub(expected).abs().le(0.01).all():
        raise ValueError(f"{scenario['run_name']}: onwind capital_cost mismatch at r={rate}: "
                         f"expected {expected:.2f}, found {actual.unique()}")


def calculate_h2_output_full_load_hours(n):
    """Calculate snapshot-weighted H2 output hours per optimized H2-side MW."""
    carrier = "H2 Electrolysis"
    energy = n.stats.energy_balance(
        components="Link",
        carrier=carrier,
        bus_carrier="H2",
        at_port="bus1",
        groupby="carrier",
        aggregate_across_components=True,
        direction="supply",
        round=12,
    ).get(carrier, 0.0)
    capacity = n.stats.optimal_capacity(
        components="Link",
        carrier=carrier,
        bus_carrier="H2",
        at_port="bus1",
        groupby="carrier",
        aggregate_across_components=True,
        round=12,
    ).get(carrier)
    if pd.isna(capacity) or capacity <= 0:
        return float("nan")
    if pd.isna(energy):
        energy = 0.0
    return round(float(energy) / float(capacity), 1)


def extract_network_statistics(record):
    """Load exactly one network and return compact one-row tables."""
    import pypsa

    pypsa.options.params.statistics.nice_names = False
    pypsa.options.params.statistics.drop_zero = False
    pypsa.options.params.statistics.round = 6
    print(f"Importing network from: {record['file']}", flush=True)
    n = pypsa.Network(record["file"])
    try:
        validate_onwind(n, record)
        index = pd.MultiIndex.from_tuples([tuple(record[key] for key in INDEX_COLS)], names=INDEX_COLS)
        tables = {name: pd.DataFrame(index=index) for name in TABLE_NAMES}

        def assign(name, series):
            for column, value in series.items():
                tables[name].loc[index[0], column] = value

        shedding = n.stats.energy_balance(carrier="load shedding", groupby="bus_carrier",
                                         aggregate_across_components=True).round(1)
        assign("load_shedding_load_shedding", shedding.loc[lambda x: x > 0])
        for carrier in BALANCES:
            if carrier not in n.buses.carrier.unique():
                continue
            name = f"balance_dict_{carrier}"
            assign(name, n.stats.energy_balance(bus_carrier=carrier, groupby="carrier",
                                               aggregate_across_components=True).div(1e6).round(1))
            if carrier == "AC" and "low voltage" in n.buses.carrier.unique():
                assign(name, n.stats.energy_balance(bus_carrier="low voltage", groupby="carrier",
                                                   aggregate_across_components=True).div(1e6).round(1))
                tables[name] = tables[name].drop(columns="electricity distribution grid", errors="ignore")

        for carrier in ["AC", "H2"]:
            name = f"optimal_capacity_dict_{carrier}"
            assign(name, n.stats.optimal_capacity(components=["Generator", "Link", "StorageUnit"],
                   bus_carrier=carrier, groupby="carrier", aggregate_across_components=True)
                   .loc[lambda x: x > 0].div(1e3).round(1))
            if carrier == "AC" and "low voltage" in n.buses.carrier.unique():
                assign(name, n.stats.optimal_capacity(components=["Generator", "Link", "StorageUnit"],
                       bus_carrier="low voltage", groupby="carrier", aggregate_across_components=True)
                       .loc[lambda x: x > 0].div(1e3).round(1))
                tables[name] = tables[name].drop(columns="electricity distribution grid", errors="ignore")
            tables[name] = tables[name].drop(columns="load shedding", errors="ignore")

        assign("full_load_hours_dict_H2", pd.Series({"H2 Electrolysis": calculate_h2_output_full_load_hours(n)}))

        assign("costs_dict_capex", n.stats.capex().dropna().groupby("carrier").sum().div(1e9).round(4))
        assign("costs_dict_opex", n.stats.opex().dropna().groupby("carrier").sum().div(1e9).round(4))
        stores = n.stats.expanded_capacity(components=["Store"], groupby="carrier", aggregate_across_components=True)
        assign("stores", stores.div(1e3).round(1).reindex(["H2 Store Tank", "H2 UHS", "battery", "home battery"]))
        tables["stores"].columns.name = "bus"

        prices = n.stats.prices(groupby_time=True, weighting="load")
        assign("marginal_prices", pd.Series({"H2 export bus": float("nan")}))
        carriers = ["H2", "NH3", "FT", "HBI", "steel", "STEEL", "industry methanol", "shipping methanol", "MEOH", "H2O"]
        for carrier in carriers:
            buses = n.buses.index[n.buses.index.str.contains(carrier)]
            assign("marginal_prices", prices.reindex(buses.intersection(prices.index)))
        tables["marginal_prices"].columns.name = "bus"

        gwkm = pd.DataFrame({key: calculate_gwkm(n, key) for key in ["optimal", "added", "existing"]})
        gwkm["ratio"] = gwkm["added"] / gwkm["existing"].replace(0, float("nan"))
        for carrier in ["AC", "H2 pipeline"]:
            assign(f"gwkm_dict_{carrier}", gwkm.reindex([carrier]).iloc[0])
        return dict(schema_version=SCHEMA_VERSION, record=record, tables=tables)
    finally:
        # PyPSA closes its importer itself; Network has no public close() API.
        del n


def extract_to_file(manifest_path, job_id, output):
    manifest = read_manifest(manifest_path)
    record = next(record for record in manifest["networks"] if record["job_id"] == job_id)
    result = extract_network_statistics(record)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(output)


def merge_statistics(manifest_path, inputs):
    manifest = read_manifest(manifest_path)
    expected = {record["job_id"]: record for record in manifest["networks"]}
    results = {}
    for path in inputs:
        with Path(path).open("rb") as handle:
            result = pickle.load(handle)
        job_id = result["record"]["job_id"]
        if result["schema_version"] != SCHEMA_VERSION or result["record"] != expected.get(job_id):
            raise ValueError(f"Stale or unexpected extraction result: {path}")
        if job_id in results:
            raise ValueError(f"Duplicate extraction result: {path}")
        results[job_id] = result
    if set(results) != set(expected):
        raise ValueError("Extraction results do not cover every manifest network")
    ordered = [results[record["job_id"]] for record in manifest["networks"]]
    settings = manifest["settings"]
    destination = Path(settings["summary_dir"])
    destination.mkdir(parents=True, exist_ok=True)
    merged = {}
    for name in TABLE_NAMES:
        merged[name] = pd.concat([result["tables"][name] for result in ordered]).sort_index()
        to_csv_nafix(merged[name], destination / f"{name}.csv")
    nc_files = pd.DataFrame(manifest["networks"]).set_index(INDEX_COLS)[["file"]].sort_index()
    to_csv_nafix(nc_files, destination / "nc_files.csv")
    plot_config = yaml.safe_load(Path(settings["plot_config"]).read_text())["data"]
    prepared = prepare_dataframe(merged["marginal_prices"], pd.IndexSlice[:, :, :, :],
                                 plot_config["index_levels_to_drop"], set_scen_col_H2G, drop_zero=False)
    scen_filter = plot_config["scen_filter"]
    if scen_filter:
        prepared = prepared.query("scen in @scen_filter")
    to_csv_nafix(prepared, destination / "marginal_prices_prepared.csv")
    print(f"Merged {len(ordered)} networks into {destination}", flush=True)
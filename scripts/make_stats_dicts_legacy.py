"""Preserved pre-parallel standalone script (including local pre-refactor changes).

Run from the repository root. Edit output_suffix/query below as before.
This intentionally retains the original interactive plotting at the end.
"""
from pathlib import Path
import re
from pyparsing import col
import yaml
import pandas as pd
idx_slice = pd.IndexSlice
from itertools import product
import pypsa
import matplotlib.pyplot as plt
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=DeprecationWarning)

from plot_helpers import (
    chdir_to_root_dir,
    to_csv_nafix,
    prepare_dataframe,
    set_scen_col_H2G,
)

chdir_to_root_dir()

#%%

# output_suffix = "main"
# query = "clusters == '10' and discountrate == 0.1046 and sopts == '1H'"

# output_suffix = "3H"
# query = "clusters == '10' and discountrate == 0.1046 and sopts == '3H'"

# output_suffix = "export_store"
# query = "clusters == '11' and sopts == '1H'"

output_suffix = "wacc"
query = "(clusters == '10' and discountrate != 0.1046 and sopts == '1H') or (clusters == '10' and country in ['MR'] and sopts == '1H')"

run_name_prefix = "scenarios_H2G"

sdir = Path.cwd() / "results" / f"{run_name_prefix}_summary_{output_suffix}"
sdir.mkdir(exist_ok=True, parents=True)
nc_files_query = query

run_names = [
    "H2G_A_CD_2035", "H2G_A_DZ_2035", "H2G_A_EG_2035", "H2G_A_ET_2035",
    "H2G_A_GH_2035", "H2G_A_KE_2035", "H2G_A_MA_2035", "H2G_A_MR_2035",
    "H2G_A_NA_2035", "H2G_A_NG_2035", "H2G_A_TN_2035", "H2G_A_TZ_2035", "H2G_A_ZA_2035",
    "H2G_A_CD_2050", "H2G_A_DZ_2050", "H2G_A_EG_2050", "H2G_A_ET_2050",
    "H2G_A_GH_2050", "H2G_A_KE_2050", "H2G_A_MA_2050", "H2G_A_MR_2050",
    "H2G_A_NA_2050", "H2G_A_NG_2050", "H2G_A_TN_2050", "H2G_A_TZ_2050", "H2G_A_ZA_2050"
]

#%%

def extract_wildcards_from_filename(filename):
    """Extract scenario parameters using the PyPSA-Earth filename pattern."""
    pattern = (
        r"elec_s([a-zA-Z0-9]*)_"
        r"([0-9]+(?:m|flex)?|all|min)_"
        r"ec_l([vcl](?:[0-9.]+|opt|all)|all)_"
        r"([^_]*)_"
        r"([a-zA-Z0-9+\-.]+)_"
        r"(20[2-9][0-9]|2100)_"
        r"([0-9.]+)_"
        r"([a-zA-Z0-9+\-.]+)_"
        r"([0-9]+(?:\.[0-9]+)?)export\.nc"
    )
    match = re.search(pattern, filename)
    if match:
        simpl, clusters, ll, opts, sopts, year, discountrate, demand, h2export = match.groups()
        return {
            "simpl": simpl if simpl else "", "clusters": clusters, "ll": ll,
            "opts": opts if opts else "", "sopts": sopts, "year": int(year),
            "discountrate": float(discountrate), "demand": demand, "h2export": float(h2export),
        }
    return None


def collect_files_from_directories(all_postnetworks_dir):
    """Collect actual .nc files, excluding xarray metadata files."""
    files_in_folder = {}
    for run_name, path in all_postnetworks_dir.items():
        if path.exists() and path.is_dir():
            files_in_folder[run_name] = [f for f in path.glob('*.nc') if f.is_file()]
        else:
            files_in_folder[run_name] = []
    for key, files in files_in_folder.items():
        print(f"Files in {key}:")
        for file in files:
            print(f"  {file}")
    return files_in_folder


def init_stats_dict(network_files, keys, name):
    return {key: pd.concat([pd.DataFrame(index=network_files.index)]) for key in keys}


def save_stats_dict(stats_dict, stats_name, path_dir):
    for key, df in stats_dict.items():
        to_csv_nafix(df, path_dir / f"{stats_name}_{key}.csv")
        print(f"Saved {key} to {path_dir / f'{stats_name}_{key}.csv'}")


configs_dict = {
    run_name: yaml.safe_load(Path(f"configs/{run_name_prefix}/config.{run_name}.yaml").read_text())
    for run_name in run_names
}
postnetworks_dict = {
    run_name: Path.cwd() / configs_dict[run_name]["results_dir"] / run_name / "postnetworks"
    for run_name in run_names
}
files_in_folder_dict = collect_files_from_directories(postnetworks_dict)
cols = ["run_name_prefix", "run_name", "country", "year", "simpl", "clusters", "ll", "opts", "sopts", "discountrate", "demand", "h2export"]
nc_files_data = []
for run_name in run_names:
    config = configs_dict[run_name]
    countries = config["countries"]
    if len(countries) > 1:
        raise ValueError(f"Run {run_name} has multiple countries: {countries}.")
    country = countries[0] if countries else "unknown"
    for file in files_in_folder_dict.get(run_name, []):
        wcs = extract_wildcards_from_filename(file.name)
        if wcs:
            nc_files_data.append({"run_name_prefix": run_name_prefix, "run_name": run_name,
                                  "country": country, "file": file, **wcs})
            print(f"Adding nc file for {run_name}: {file.name}")
nc_files = pd.DataFrame(nc_files_data).set_index(cols) if nc_files_data else pd.DataFrame(columns=cols + ["file"]).set_index(cols)
if nc_files.empty:
    raise ValueError("No files found for the given run names and wildcards. Please check the configurations and file names.")

#%%

def calculate_gwkm(n, selection=None, decimals=1, which="optimal"):
    if selection is None:
        selection = ["H2 pipeline", "H2 pipeline retrofitted", "gas pipeline", "gas pipeline new", "DC"]
    gwkm = n.links.loc[n.links.carrier.isin(selection)]
    if which == "optimal":
        link_request, line_request = "p_nom_opt", "s_nom_opt"
    elif which == "added":
        link_request, line_request = "(p_nom_opt - p_nom)", "(s_nom_opt - s_nom)"
    elif which == "existing":
        link_request, line_request = "p_nom", "s_nom"
    gwkm = gwkm.eval(f"length*{link_request}").groupby(gwkm.carrier).sum() / 1e3
    gwkm["AC"] = n.lines.eval(f"length*{line_request}").sum() / 1e3
    gwkm.index.name = None
    return gwkm.round(decimals)


nc_files = nc_files.query(nc_files_query)
balance_dict = init_stats_dict(nc_files, keys=[
    "AC", "H2", "oil", "gas", "co2 stored", "co2", "biogas", "H2O", "H2O_desalinated", "solid biomass"
], name="bus_carrier")
optimal_capacity_dict = init_stats_dict(nc_files, keys=["AC", "H2"], name="bus_carrier")
costs_dict = init_stats_dict(nc_files, keys=["capex", "opex"], name="costs")
load_shedding = init_stats_dict(nc_files, keys=["load_shedding"], name="bus_carrier")
marginal_prices = pd.DataFrame(index=nc_files.index, columns=["H2 export bus"])
marginal_prices.columns.name = "bus"
gwkm_dict = {
    "AC": pd.DataFrame(index=nc_files.index, columns=["optimal", "added", "existing", "ratio"]),
    "H2 pipeline": pd.DataFrame(index=nc_files.index, columns=["optimal", "added", "existing", "ratio"])
}
stores = pd.DataFrame(index=nc_files.index, columns=["H2 Store Tank", "H2 UHS", "battery", "home battery"])
stores.columns.name = "bus"

pypsa.options.params.statistics.nice_names = False
pypsa.options.params.statistics.drop_zero = False
pypsa.options.params.statistics.round = 6

for nc_files_idx in nc_files.index:
    file_path = str(nc_files.at[nc_files_idx, "file"])
    print(f"Importing network from: {file_path}", flush=True)
    try:
        n = pypsa.Network(file_path)
    except Exception as e:
        print(f"WARNING: Could not load network file {file_path}")
        print(f"  Error: {type(e).__name__}: {str(e)[:100]}...")
        print("  Skipping this file.")
        continue

    scenario = dict(zip(nc_files.index.names, nc_files_idx))
    year, r = scenario["year"], scenario["discountrate"]
    investment, fom = {
        2035: (1_065_167.0, 0.012017),
        2050: (1_019_137.5, 0.011775),
    }[year]
    annuity = lambda lifetime: r / (1 - (1 + r) ** (-lifetime)) if r else 1 / lifetime
    expected = investment * (annuity(30) + fom)
    expected += 148_151 * (annuity(40) + 0.02)
    actual = n.generators.loc[n.generators.carrier.eq("onwind"), "capital_cost"]
    if actual.empty or not actual.sub(expected).abs().le(0.01).all():
        raise ValueError(
            f"{scenario['run_name']}: onwind capital_cost mismatch at r={r}: "
            f"expected {expected:.2f}, found {actual.unique()}"
        )

    ds = n.stats.energy_balance(carrier="load shedding", groupby="bus_carrier",
                                aggregate_across_components=True).round(1).loc[lambda x: x > 0]
    load_shedding["load_shedding"].loc[nc_files_idx, ds.index] = ds.values

    for bus_carrier in balance_dict.keys():
        if bus_carrier not in n.buses.carrier.unique():
            continue
        ds = n.stats.energy_balance(bus_carrier=bus_carrier, groupby="carrier",
                                    aggregate_across_components=True).div(1e6).round(1)
        balance_dict[bus_carrier].loc[nc_files_idx, ds.index] = ds.values
        if bus_carrier == "AC" and "low voltage" in n.buses.carrier.unique():
            ds = n.stats.energy_balance(bus_carrier="low voltage", groupby="carrier",
                                        aggregate_across_components=True).div(1e6).round(1)
            balance_dict[bus_carrier].loc[nc_files_idx, ds.index] = ds.values
            balance_dict[bus_carrier] = balance_dict[bus_carrier].drop("electricity distribution grid", axis=1)

    for bus_carrier in optimal_capacity_dict.keys():
        ds = n.stats.optimal_capacity(components=["Generator", "Link", "StorageUnit"],
                bus_carrier=bus_carrier, groupby="carrier", aggregate_across_components=True
            ).loc[lambda x: x > 0].div(1e3).round(1)
        optimal_capacity_dict[bus_carrier].loc[nc_files_idx, ds.index] = ds.values
        if bus_carrier == "AC" and "low voltage" in n.buses.carrier.unique():
            ds = n.stats.optimal_capacity(components=["Generator", "Link", "StorageUnit"],
                    bus_carrier="low voltage", groupby="carrier", aggregate_across_components=True
                ).loc[lambda x: x > 0].div(1e3).round(1)
            if not ds.empty:
                optimal_capacity_dict[bus_carrier].loc[nc_files_idx, ds.index] = ds.values
                optimal_capacity_dict[bus_carrier] = optimal_capacity_dict[bus_carrier].drop("electricity distribution grid", axis=1)
        optimal_capacity_dict[bus_carrier] = optimal_capacity_dict[bus_carrier].drop("load shedding", axis=1)

    ds = n.stats.capex().dropna().groupby("carrier").sum().div(1e9).round(4)
    costs_dict["capex"].loc[nc_files_idx, ds.index] = ds.values
    ds = n.stats.opex().dropna().groupby("carrier").sum().div(1e9).round(4)
    costs_dict["opex"].loc[nc_files_idx, ds.index] = ds.values
    ec_stores = n.stats.expanded_capacity(components=["Store"], groupby="carrier", aggregate_across_components=True)
    cols = stores.columns.intersection(ec_stores.index)
    stores.loc[nc_files_idx, cols] = ec_stores.div(1e3).round(1)[cols]

    bus_carriers_to_price = ["H2", "NH3", "FT", "HBI", "steel", "STEEL", "industry methanol", "shipping methanol", "MEOH", "H2O"]
    prices_load_weighted = n.stats.prices(groupby_time=True, weighting="load")
    for bus_carrier in bus_carriers_to_price:
        matching_buses = n.buses.index[n.buses.index.str.contains(bus_carrier)]
        for bus in matching_buses:
            if bus in prices_load_weighted.index:
                marginal_prices.at[nc_files_idx, bus] = prices_load_weighted[bus]

    df_gwkm = pd.DataFrame({key: calculate_gwkm(n, which=key) for key in ["optimal", "added", "existing"]})
    df_gwkm["ratio"] = df_gwkm["added"] / df_gwkm["existing"].replace(0, pd.NA)
    gwkm_dict["AC"].loc[nc_files_idx, :] = df_gwkm.loc["AC", ["optimal", "added", "existing", "ratio"]].values
    gwkm_dict["H2 pipeline"].loc[nc_files_idx, :] = df_gwkm.loc["H2 pipeline", ["optimal", "added", "existing", "ratio"]].values

# %%
to_csv_nafix(nc_files, sdir / "nc_files.csv")
save_stats_dict(balance_dict, "balance_dict", sdir)
save_stats_dict(optimal_capacity_dict, "optimal_capacity_dict", sdir)
save_stats_dict(costs_dict, "costs_dict", sdir)
save_stats_dict(load_shedding, "load_shedding", sdir)
to_csv_nafix(stores, sdir / "stores.csv")
print(f"Saved stores to {sdir / 'stores.csv'}")
to_csv_nafix(marginal_prices, sdir / "marginal_prices.csv")
print(f"Saved marginal_prices to {sdir / 'marginal_prices.csv'}")

plot_summary_config = yaml.safe_load(Path("plot_summary.yaml").read_text())
index_levels_to_drop = plot_summary_config["data"]["index_levels_to_drop"]
scen_filter = plot_summary_config["data"]["scen_filter"]
available_countries = nc_files.index.get_level_values("country").unique().tolist()
available_years = nc_files.index.get_level_values("year").unique().tolist()
idx_group_all = idx_slice[[run_name_prefix], :, available_countries, available_years]
marginal_prices_prepared = prepare_dataframe(
    marginal_prices, idx_group_all, index_levels_to_drop, set_scen_col_H2G, drop_zero=False
)
if scen_filter:
    marginal_prices_prepared = marginal_prices_prepared.query("scen in @scen_filter")
to_csv_nafix(marginal_prices_prepared, sdir / "marginal_prices_prepared.csv")
print(f"Saved marginal_prices_prepared to {sdir / 'marginal_prices_prepared.csv'}")
save_stats_dict(gwkm_dict, "gwkm_dict", sdir)

# %%

h2_buses = n.buses[n.buses.index.str.endswith("H2")].index
h2_prices_per_t = n.buses_t.marginal_price[h2_buses] * 33.3333 / 1000
h2_prices_per_t.round(0).plot(legend=False, title="H2 €/kg", drawstyle='steps')
plt.show()
# %%

load_shedding["load_shedding"].loc[(load_shedding["load_shedding"] > 100).any(axis=1)]

# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
# SPDX-FileCopyrightText: Open Energy Transition gGmbH
#
# SPDX-License-Identifier: MIT
import logging
from pathlib import Path

import pandas as pd
import pypsa

from scripts._helpers import (
    configure_logging,
    load_costs,
    set_scenario_config,
)
from scripts.isie._helpers import (
    disable_config,
    globalize_technology,
    make_technologies_expandable,
)
from scripts.isie.final_adjustment_regionalize import readjust_tennet_storages

from scripts.cba.simplify_sb_network import move_bus_carrier_and_cleanup


def add_batteries(
    n: pypsa.Network, 
    carrier: str, 
    costs: pd.DataFrame, 
    nodes: pd.Index,
):

    n.add("Carrier", carrier)

    n.add(
        "Bus",
        nodes + f" {carrier}",
        location=nodes,
        carrier=carrier,
        unit="MWh_el",
    )

    n.add(
        "Store",
        nodes + f" {carrier}-{year}",
        bus=nodes + f" {carrier}",
        location=nodes,
        e_cyclic=True,
        e_nom_extendable=True,
        carrier=carrier,
        capital_cost=costs.at[f"{carrier} storage", "capital_cost"],
        lifetime=costs.at["battery storage", "lifetime"],
    )

    n.add(
        "Link",
        nodes + f" {carrier} charger-{year}",
        bus0=nodes,
        bus1=nodes + f" {carrier}",
        carrier=f"{carrier} charger",
        efficiency=costs.at["battery inverter", "efficiency"] ** 0.5,
        capital_cost=costs.at[f"{carrier} inverter", "capital_cost"],
        p_nom_extendable=True,
        lifetime=costs.at["battery inverter", "lifetime"],
    )

    n.add(
        "Link",
        nodes + f" {carrier} discharger-{year}",
        bus0=nodes + f" {carrier}",
        bus1=nodes,
        carrier=f"{carrier} discharger",
        efficiency=costs.at["battery inverter", "efficiency"] ** 0.5,
        marginal_cost=costs.at[f"{carrier} storage", "marginal_cost"],
        p_nom_extendable=True,
        lifetime=costs.at["battery inverter", "lifetime"],
    )

    return n


def readjust_tennet_load(
    n: pypsa.Network,
    tennet_xlsx: str,
    refactor: dict | bool = False,
    scenario: str = "KM",
    year: int = 2050,
) -> pypsa.Network:
    """
    Replace NL electricity loads with TenneT's TSO/DSO demand profiles,

    Parameters
    ----------
    n : pypsa.Network
        Network whose NL electricity loads are replaced.
    tennet_xlsx : str
        Path to TenneT's Excel file.
    scenario : str, default "KM"
        Scenario name.
    year : int, default 2050
        Target year.

    Returns
    -------
    pypsa.Network
        The network with the new TSO and DSO loads.
    """
    df_profile = pd.read_excel(
        tennet_xlsx,
        sheet_name="Hourly demand profiles",
        header=[0, 1, 2, 3],
        index_col=0,
    )

    df_profile = df_profile[scenario][year]
    df_profile.columns = df_profile.columns.map("_".join)

    hours = (n.snapshots - n.snapshots[0]).total_seconds() / 3600 + 1
    df_profile.index = df_profile.index.map(dict(zip(hours.astype(int), n.snapshots)))
    df_profile = df_profile.loc[df_profile.index.dropna()]

    if refactor:
        for k, v in refactor.items():
            df_profile[k] *= v

    to_change = n.loads[
        (n.loads["carrier"] == "electricity")
        & (n.loads["bus"].map(n.buses.country) == "NL")
    ].index[0]

    n.loads_t.p_set[to_change] = -df_profile.T.sum()

    return n


logger = logging.getLogger(__name__)

if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "final_adjustment",
            configfiles="config/config.tyndp-isie.yaml",
            clusters="all",
            opts="",
            sector_opts="",
            planning_horizons=2050,
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    tennet_adjustment = snakemake.params.tennet_adjustment
    tennet_xlsx = tennet_adjustment["tennet_xlsx"]
    if tennet_xlsx and Path(tennet_xlsx).exists():
        logger.info(f"Retrieving TenneT's data from {tennet_xlsx}")
    else:
        tennet_adjustment = disable_config(tennet_adjustment)
        logger.info("No TenneT's data available, disabling related config.")

    costs = load_costs(snakemake.input.tech_costs)
    year = int(snakemake.wildcards.horizon)
    n = pypsa.Network(snakemake.input.network)

    move_bus_carrier_and_cleanup(n, from_carrier="low voltage")

    if tennet_adjustment["load"]["enable"]:
        n = readjust_tennet_load(
            n, tennet_xlsx, refactor=tennet_adjustment["load"]["refactor"], year=year
        )

    battery_system = tennet_adjustment["battery_system"]
    if battery_system["TSO"]["enable"]:
        n = readjust_tennet_storages(
            n,
            tennet_xlsx,
            carrier="battery",
            battery_system=battery_system["TSO"],
            year=year,
            regionalized=False,
        )

    if battery_system["DSO"]["enable"]:
        n = add_batteries(n, "home battery", costs, nodes=pd.Index(["NL00"]))

        n = readjust_tennet_storages(
            n,
            tennet_xlsx,
            carrier="home battery",
            battery_system=battery_system["DSO"],
            year=year,
            regionalized=False,
        )

    n = globalize_technology(n, tennet_adjustment["globalize_tech"], regionalize=False)

    n = make_technologies_expandable(
        n,
        extendable_carriers=snakemake.config["electricity"]["extendable_carriers"],
        min_ext_factor=tennet_adjustment["min_ext_factor"],
    )

    n.export_to_netcdf(snakemake.output.network)

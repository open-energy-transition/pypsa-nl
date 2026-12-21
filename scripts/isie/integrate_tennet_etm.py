# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
# SPDX-FileCopyrightText: Open Energy Transition gGmbH
#
# SPDX-License-Identifier: MIT
"""Integrate TenneT's ETM-based capacities, loads, storages and DSR into the Dutch network."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pypsa

from scripts.isie.regionalize_netherlands import WEIGHTING_COLS, drop_buses_component

if TYPE_CHECKING:
    from snakemake.io import Wildcards

logger = logging.getLogger(__name__)


def retrieve_local_keys(
    tennet_xlsx: str,
    filters: dict[str, list[str]] = {"CARRIER": ["Electricity"], "TYPE": ["Demand"]},
) -> pd.DataFrame:
    """
    Read the keys represented in TenneT's local model and filter them by column values.

    Parameters
    ----------
    tennet_xlsx : str
        Path to TenneT's Excel file.
    filters : dict[str, list[str]], default {"CARRIER": ["Electricity"], "TYPE": ["Demand"]}
        Column names mapped to the values to keep.

    Returns
    -------
    pd.DataFrame
        Filtered keys indexed by ETM ID with columns ``CARRIER``, ``TYPE`` and ``SECTOR``.
    """
    df = pd.read_excel(
        tennet_xlsx,
        sheet_name="keys_represented in local model",
        names=["ETM_ID", "CARRIER", "TYPE", "SECTOR"],
        index_col=0,
    )

    for column, values in filters.items():
        df = df[df[column].isin(values)]

    return df


def adjust_tennet_connection(
    n: pypsa.Network,
    tennet_capacity: dict,
    tennet_xlsx: str,
) -> pypsa.Network:
    """
    Set capacities and expansion limits of Dutch AC lines from TenneT's transfer capacities.

    Lines between NL buses without a TenneT circuit are removed.

    Parameters
    ----------
    n : pypsa.Network
        Network containing the NL transmission lines and buses.
    tennet_capacity : dict
        Settings with keys ``year``, ``type``, ``extendable`` and ``method``, plus
        ``max_circuit``, ``s_max_pu`` or ``s_nom_max`` depending on the method.
    tennet_xlsx : str
        Path to TenneT's Excel file.

    Returns
    -------
    pypsa.Network
        The modified network.

    Raises
    ------
    ValueError
        If the capacity year is unsupported or lines are extendable without a known method.
    """

    cap_year_config = {
        "2040": {
            "sheet_name": "Transfer capacities 2040",
            "columns": [
                "circuit",
                "summer max",
                "winter max",
                "summer effective",
                "winter effective",
            ],
        },
        "2026": {
            "sheet_name": "Transfer capacities",
            "columns": [
                "circuit",
                "winter max",
                "winter effective",
            ],
        },
    }

    year = str(tennet_capacity["year"])
    if year not in cap_year_config:
        raise ValueError(
            f"Unsupported capacity year: {year}. "
            f"Available years: {', '.join(cap_year_config)}"
        )
    config = cap_year_config[year]

    df_cap = pd.read_excel(
        tennet_xlsx,
        sheet_name=config["sheet_name"],
        header=0,
        index_col=0,
    ).filter(like="R", axis=0)
    df_cap.columns = config["columns"]

    buses = n.buses.index[n.buses.country == "NL"]

    mask0 = n.lines.bus0.isin(buses)
    mask1 = n.lines.bus1.isin(buses)

    df = n.lines[(n.lines.carrier == "AC") & mask0 & mask1].copy()

    # create row-wise frozenset keys
    df_cap["bus_set"] = [
        frozenset([f"NL{i[1:3]}", f"NL{i[5:7]}"]) for i in df_cap.index
    ]
    df["bus_set"] = [frozenset((b0, b1)) for b0, b1 in zip(df["bus0"], df["bus1"])]

    # Remove networks not defined in tennet_capacity
    missing = list(df["bus_set"][~df["bus_set"].isin(df_cap["bus_set"])].index)
    if missing:
        print(f"Dropping line: {missing} ")
        df = df.drop(missing)
        n.remove("Line", missing)

    df = df.reset_index().merge(df_cap, on="bus_set").set_index("name")

    # map capacities
    n.lines.loc[df.index, "s_nom"] = df[tennet_capacity["type"]]

    n.lines.loc[df.index, "s_nom_extendable"] = True

    if tennet_capacity["extendable"]:
        if tennet_capacity["method"] == "circuit":
            n.lines.loc[df.index, "s_nom_max"] = np.maximum(
                tennet_capacity["max_circuit"]
                / df["circuit"]
                * df[tennet_capacity["type"]],
                df[tennet_capacity["type"]],
            )
            log_info = (
                f"extendable by a maximum of {tennet_capacity['max_circuit']} per line"
            )
        elif tennet_capacity["method"] == "s_max_pu":
            n.lines.loc[df.index, "s_nom_max"] = (
                df[tennet_capacity["type"]] * tennet_capacity["s_max_pu"]
            )
            log_info = (
                f"extendable by a factor of {tennet_capacity['s_nom_max']} per line"
            )
        elif tennet_capacity["method"] == "s_nom_max":
            n.lines.loc[df.index, "s_nom_max"] = np.maximum(
                tennet_capacity["s_nom_max"],
                df[tennet_capacity["type"]],
            )
            log_info = (
                f"extendable by a up to {tennet_capacity['s_nom_max']} MW per line"
            )
        else:
            raise ValueError(
                "Transmission network are extendable but no method defined."
            )

    else:
        n.lines.loc[df.index, "s_nom_max"] = df[tennet_capacity["type"]]
        log_info = "not extendable, but subtractable"

    n.lines.loc[df.index, "s_max_pu"] = 1.0

    logger.info(
        "Readjust transmission:\n"
        f"- Value based on {year} {tennet_capacity['type']} capacity.\n"
        f"- Set transmission line to {log_info}.\n"
        "- Distributed using TenneT's factor."
    )
    return n


def extract_regionalization(
    tennet_xlsx: str,
    scenario: str = "KM",
    year: int = 2050,
    filter: dict[str, list[str]] = {"CARRIER": ["Electricity"]},
    weight_level: bool = False,
) -> pd.DataFrame:
    """
    Extract TenneT's regionalisation keys per NL region from the Excel file.

    Parameters
    ----------
    tennet_xlsx : str
        Path to TenneT's Excel file.
    scenario : str, default "KM"
        Scenario name.
    year : int, default 2050
        Target year.
    filter : dict[str, list[str]], default {"CARRIER": ["Electricity"]}
        Column-level names mapped to the values to keep.
    weight_level : bool, default False
        If True, weight TSO and DSO keys by TenneT's TSO/DSO split.

    Returns
    -------
    pd.DataFrame
        Regionalisation keys with ``LEVEL_SECTOR`` columns, indexed by two-digit region (bus) number.
    """

    df_region = pd.read_excel(
        tennet_xlsx,
        sheet_name="Regionalisation keys 16 regions",
        header=[0, 1, 2, 3, 4, 5, 6],
        index_col=0,
    )

    df_region = df_region.loc[~df_region.index.duplicated(keep="first")]
    df_region = df_region[scenario][year]

    for key, values in filter.items():
        df_region = df_region.loc[
            :, df_region.columns.get_level_values(key).isin(values)
        ]

    keep = ["CARRIER", "LEVEL", "TYPE", "SECTOR"]
    drop = [x for x in df_region.columns.names if x not in keep]

    df_region.columns = df_region.columns.droplevel(drop)
    df_region = df_region.drop("Total").dropna()
    df_region["bus"] = [str(i).split("_")[0] for i in df_region.index]
    df_region["bus"] = df_region["bus"].apply(lambda x: f"0{x}" if len(x) == 1 else x)
    df_region = df_region.set_index("bus")

    if weight_level:
        df_split = pd.read_excel(
            tennet_xlsx,
            sheet_name="TSO_DSO_split",
            header=[0],
            index_col=[0, 1, 2],
        )
        s_split = df_split[f"{scenario}_{year}"]

        factors = df_region.columns.map(
            lambda c: (
                (1 - s_split[c[0]][c[2]][c[3]])
                if c[1] == "DSO"
                else s_split[c[0]][c[2]][c[3]]
            )
        )

        df_region = df_region.mul(factors, axis="columns")

    keep = ["LEVEL", "SECTOR"]
    drop = [x for x in df_region.columns.names if x not in keep]

    df_region.columns = df_region.columns.droplevel(drop).map("_".join)

    return df_region


def readjust_tennet_load(
    n: pypsa.Network,
    tennet_xlsx: str,
    refactor: dict[str, float] | bool = False,
    scenario: str = "KM",
    year: int = 2050,
    regionalized: bool = True,
) -> None:
    """
    Replace NL electricity loads in place with TenneT's TSO/DSO demand profiles.

    Profiles are distributed with TenneT's regionalisation keys if ``regionalized``, otherwise aggregated to NL00.

    Parameters
    ----------
    n : pypsa.Network
        Network whose NL electricity loads are replaced.
    tennet_xlsx : str
        Path to TenneT's Excel file.
    refactor : dict[str, float] | bool, default False
        Profile column names mapped to scaling factors; False disables scaling.
    scenario : str, default "KM"
        Scenario name.
    year : int, default 2050
        Target year.
    regionalized : bool, default True
        If True, distribute loads over the regional NL buses.

    Returns
    -------
    None
    """

    to_drop = n.loads[
        (n.loads["carrier"] == "electricity")
        & (n.loads["bus"].map(n.buses.country) == "NL")
    ].index

    n.remove("Load", to_drop)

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

        refactor_text = "\n- Conduct the following refactor for loads:\n" + "\n".join(
            f"  - {key}: {value}" for key, value in refactor.items()
        )

    else:
        refactor_text = ""

    if regionalized:
        df_region = extract_regionalization(
            tennet_xlsx,
            scenario=scenario,
            year=year,
            filter={"CARRIER": ["Electricity"], "TYPE": ["Demand"]},
            weight_level=False,
        )

        # TODO Bug: Other_demand are in conflict, split indicate fully TSO, timeseries are in DSO, select DSO
        df_region = df_region.rename(columns={"TSO_Other_demand": "DSO_Other_demand"})

        for operator in ["TSO", "DSO"]:
            df1 = df_region.filter(like=operator).copy()
            df2 = df_profile.filter(like=operator).copy()

            columns = df1.columns.intersection(df2.columns)
            columns_missing = df1.columns.difference(df2.columns)

            if not columns_missing.empty:
                logger.info(f"Missing columns: {columns_missing}")

            df1 = df1[columns]
            df2 = df2[columns]

            df_dynamic = -df2 @ df1.T
            df_dynamic = df_dynamic.loc[:, df_dynamic.sum() > 0]

            voltage = "RETE" if operator == "DSO" else ""
            bus = df_dynamic.columns.astype(str)
            df_static = pd.DataFrame(
                {
                    "bus": "NL" + bus + voltage,
                    "carrier": "electricity",
                },
                index="NL" + bus + operator,
            )
            df_dynamic.columns = "NL" + bus + operator

            n.add(
                "Load",
                df_static.index,
                bus=df_static["bus"],
                carrier=df_static["carrier"],
                p_set=df_dynamic,
            )
    else:
        for operator in ["TSO", "DSO"]:
            df_dynamic = -df_profile.filter(like=operator).T.sum()
            voltage = "RETE" if operator == "DSO" else ""

            n.add(
                "Load",
                "NL00 " + operator,
                bus="NL00" + voltage,
                carrier="electricity",
                p_set=df_dynamic,
            )

    logger.info(
        "Readjust load:\n"
        "- Split NL demand to TSO and DSO,\n"
        "- Distributed using TenneT's factor." + refactor_text
    )


def readjust_tennet_storages(
    n: pypsa.Network,
    tennet_xlsx: str,
    carrier: str,
    battery_system: dict,
    scenario: str = "KM",
    year: int = 2050,
    regionalized: bool = True,
) -> None:
    """
    Set NL battery store and charger/discharger capacities and extendability in place from ``battery_system``.

    Capacities are distributed with TenneT's regionalisation keys if ``regionalized``, otherwise assigned to NL00.

    Parameters
    ----------
    n : pypsa.Network
        Network containing the NL battery stores and links.
    tennet_xlsx : str
        Path to TenneT's Excel file.
    carrier : str
        Battery carrier name; ``home battery`` is placed at DSO level, others at TSO level.
    battery_system : dict
        Battery settings with keys ``power_cap``, ``max_load`` and
        ``extendable``.
    scenario : str, default "KM"
        Scenario name.
    year : int, default 2050
        Target year.
    regionalized : bool, default True
        If True, distribute capacities over the regional NL buses.

    Returns
    -------
    None
    """

    level = "DSO" if carrier == "home battery" else "TSO"

    if regionalized:
        factor = extract_regionalization(
            tennet_xlsx,
            scenario=scenario,
            year=year,
            filter={"SECTOR": ["Battery_system"]},
            weight_level=False,
        )[f"{level}_Battery_system"]

        index = factor.index
        df_sys = pd.DataFrame(
            {
                "factor": factor,
                "store_name": [f"NL{i} {carrier}-{year}" for i in index],
                "charger_name": [f"NL{i} {carrier} charger-{year}" for i in index],
                "discharger_name": [
                    f"NL{i} {carrier} discharger-{year}" for i in index
                ],
                "power_capacity": factor * battery_system["power_cap"],
                "energy_capacity": factor
                * battery_system["power_cap"]
                * battery_system["max_load"],
            }
        )

    else:
        df_sys = pd.DataFrame(
            {
                "store_name": [f"NL00 {carrier}-{year}"],
                "charger_name": [f"NL00 {carrier} charger-{year}"],
                "discharger_name": [f"NL00 {carrier} discharger-{year}"],
                "power_capacity": [battery_system["power_cap"]],
                "energy_capacity": [
                    battery_system["power_cap"] * battery_system["max_load"]
                ],
            },
            index=[0],
        )

    n.links.loc[df_sys["charger_name"], "p_nom_extendable"] = battery_system[
        "extendable"
    ]
    n.links.loc[df_sys["charger_name"], "p_nom"] = [i for i in df_sys["power_capacity"]]

    n.links.loc[df_sys["discharger_name"], "p_nom_extendable"] = battery_system[
        "extendable"
    ]
    n.links.loc[df_sys["discharger_name"], "p_nom"] = [
        i for i in df_sys["power_capacity"]
    ]

    n.stores.loc[df_sys["store_name"], "e_nom_extendable"] = battery_system[
        "extendable"
    ]
    n.stores.loc[df_sys["store_name"], "e_nom"] = [i for i in df_sys["energy_capacity"]]

    logger.info(
        "Readjust storage:\n"
        f"- Set battery to {battery_system['power_cap']} MW,\n"
        f"- All located in {level}.\n"
        "- Distributed using TenneT's factor."
    )


def drop_evs(n: pypsa.Network, countries: list[str] = ["NL"]) -> None:
    """
    Remove EV buses and their connected components in place for the given countries.

    Parameters
    ----------
    n : pypsa.Network
        Network to modify.
    countries : list[str], default ["NL"]
        Country codes whose EV buses are removed.

    Returns
    -------
    None
    """

    ev_carriers = [
        "EV Street Fixed",
        "EV Prosumer Fixed",
        "EV Street Commuter",
        "EV Prosumer Commuter",
        "EV Street Non-Commuter",
        "EV Prosumer Non-Commuter",
        "EV battery",
    ]
    drop_buses = n.buses.index[
        n.buses.carrier.isin(ev_carriers) & n.buses.country.isin(countries)
    ]
    drop_buses_component(n, drop_buses)

    logger.info(
        f"Drop the following buses in {countries} and its connected components:\n"
        f" - {drop_buses}"
    )


def distribute_dsr(
    n: pypsa.Network,
    df_dsr: pd.DataFrame,
    tennet_xlsx: str,
    year: int = 2050,
    scenario: str = "KM",
) -> None:
    """
    Add DSR generators in place by distributing NL00 DSR entries over regional TSO/DSO buses.

    Weights combine TenneT's level-weighted regionalisation keys with the annual flexibility profile shares.

    Parameters
    ----------
    n : pypsa.Network
        Network to which the DSR generators are added.
    df_dsr : pd.DataFrame
        NL00 DSR generator attributes indexed by generator name.
    tennet_xlsx : str
        Path to TenneT's Excel file.
    year : int, default 2050
        Target year.
    scenario : str, default "KM"
        Scenario name.

    Returns
    -------
    None
    """
    df_profile = pd.read_excel(
        tennet_xlsx,
        sheet_name=f"Hourly profiles {scenario}{str(year)[2:]}",
        header=[1, 2, 3, 4],
        index_col=0,
    )[f"{year}"]["Electricity"]["Flexibility"].sum()

    df_region = extract_regionalization(
        tennet_xlsx,
        scenario=scenario,
        year=year,
        filter={"CARRIER": ["Electricity"], "TYPE": ["Flexibility"]},
        weight_level=True,
    ).filter(like="DSR")

    for operator in ["TSO", "DSO"]:
        df1 = df_region.filter(like=operator).copy()
        df2 = abs(df_profile.add_prefix(f"{operator}_"))

        columns = df1.columns.intersection(df2.index)
        columns_missing = df1.columns.difference(df2.index)

        if not columns_missing.empty:
            logger.info(f"Missing columns: {columns_missing}")

        df1 = df1[columns]
        df2 = df2[columns]

        df2 = df2 / df2.sum()

        factor = df1 @ df2

        df = df_dsr.copy()
        df = df.loc[df.index.repeat(len(factor))].copy()
        df["weight"] = np.tile(factor, len(df_dsr.index))
        num_cols = df.columns.intersection(WEIGHTING_COLS)
        df[num_cols] = df[num_cols].mul(df["weight"], axis=0)

        df["bus"] = np.tile([f"NL{i}" for i in factor.index], len(df_dsr.index))
        df.index = [
            idx.replace("NL00", bus)
            for idx, bus in zip(df.index, df["bus"] + f" {operator}")
        ]

        if operator == "DSO":
            df["bus"] += "RETE"

        n.add("Generator", df.index, **df)

    logger.info(
        "Reimplement DSR:\n"
        "- Distributed using TenneT's factor by combining these keys:\n"
        + "\n".join(f"  - {index}" for index in df_region.columns)
    )


def main(
    n: pypsa.Network,
    tennet_xlsx: str,
    tennet_adjustment: dict,
    regionalize: bool,
    df_dsr: pd.DataFrame,
    wildcards: Wildcards,
) -> pypsa.Network:
    """
    Apply TenneT adjustments for transmission, storages, loads and DSR to the network.

    Parameters
    ----------
    n : pypsa.Network
        Network to modify.
    tennet_xlsx : str
        Path to TenneT's Excel file.
    tennet_adjustment : dict
        TenneT settings with keys ``battery_system``, ``load`` and ``tennet_capacity``.
    regionalize : bool
        If True, the network is regionalised and connection capacities may be adjusted.
    df_dsr : pd.DataFrame
        NL00 DSR generator attributes; skipped if empty.
    wildcards : snakemake.io.Wildcards
        Snakemake wildcards providing ``horizon`` and ``iteration``.

    Returns
    -------
    pypsa.Network
        The modified network.
    """
    year = int(wildcards.horizon)
    iteration = int(wildcards.iteration)
    battery_system = tennet_adjustment["battery_system"]
    refactor = tennet_adjustment["load"]["refactor"]

    if regionalize:
        tennet_capacity = tennet_adjustment["tennet_capacity"]
        if tennet_capacity["enable"]:
            adjust_tennet_connection(n, tennet_capacity, tennet_xlsx)

    if iteration > 0:
        print("place to be removed demand")
        df_keys = retrieve_local_keys(tennet_xlsx)
        refactor.update({"DSO_" + sector: 0 for sector in df_keys["SECTOR"].unique()})

    else:
        if battery_system["DSO"]["enable"]:
            readjust_tennet_storages(
                n,
                tennet_xlsx,
                carrier="home battery",
                battery_system=battery_system["DSO"],
                year=year,
                regionalized=regionalize,
            )

    if battery_system["TSO"]["enable"]:
        readjust_tennet_storages(
            n,
            tennet_xlsx,
            carrier="battery",
            battery_system=battery_system["TSO"],
            year=year,
            regionalized=regionalize,
        )

    if tennet_adjustment["load"]["enable"]:
        readjust_tennet_load(
            n,
            tennet_xlsx,
            refactor,
            year=year,
            regionalized=regionalize,
        )
        drop_evs(n, countries=["NL"])

    if not df_dsr.empty:
        distribute_dsr(
            n,
            df_dsr,
            tennet_xlsx,
            year=year,
        )

    return n

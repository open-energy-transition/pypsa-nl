# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
# SPDX-FileCopyrightText: Open Energy Transition gGmbH
#
# SPDX-License-Identifier: MIT
import logging

import numpy as np
import pandas as pd
import pypsa

from scripts.cba.simplify_sb_network import (
    extend_primary_fuel_sources,
    make_links_unidirectional,
    merge_offshore_hub_carriers,
    move_bus_carrier_and_cleanup,
)

logger = logging.getLogger(__name__)

WEIGHTING_COLS = [
    "p_init",
    "p_nom",
    "p_nom_max",
    "p_nom_min",
    "p_nom_mod",
    "p_nom_opt",
    "p_nom_set",
    "p_set",
    "e_initial",
    "e_nom",
    "e_nom_max",
    "e_nom_min",
    "e_nom_mod",
    "e_nom_opt",
    "e_nom_set",
    "e_set",
]

TYNDP_TECH = [
    "nuclear",
    "gas-conv-old1",
    "gas-conv-old2",
    "gas-ccgt-old1",
    "gas-ccgt-old2",
    "gas-ccgt-new",
    "gas-ccgt-ccs",
    "gas-ccgt-present1",
    "gas-ccgt-present2",
    "gas-ocgt-old",
    "gas-ocgt-new",
    "coal-old1",
    "coal-old2",
    "coal-new",
    "coal-ccs",
    "lignite-old1",
    "lignite-old2",
    "lignite-new",
    "lignite-ccs",
    "oil-light",
    "oil-heavy-old1",
    "oil-heavy-old2",
    "oil-shale-old",
    "oil-shale-new",
    "h2-ccgt",
    "other-non-res-gas-ccgt-old1",
    "other-res-biomass",
    "H2 Electrolysis",
    "SMR CC",
]

PYPSA_TECH = [
    "OCGT",
    "CCGT",
    "H2 Electrolysis",
    "SMR CC",
    "SMR",
    "H2 Fuel Cell",
    "H2 turbine",
]


def disable_config(d):
    return {
        k: disable_config(v) if isinstance(v, dict) else False if v is True else v
        for k, v in d.items()
    }


def extract_regionalization(
    tennet_xlsx: str,
    scenario: str = "KM",
    year: int = 2050,
    filter: dict[str, list[str]] = {"CARRIER": ["Electricity"]},
    merge_level: bool = False,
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
    filter : dict[str, list[str]]
        Column-level names mapped to the values to keep.
    merge_level : bool, default False
        If True, combine TSO and DSO keys using the TSO/DSO split and sum per
        sector; otherwise keep ``LEVEL_SECTOR`` columns.

    Returns
    -------
    pd.DataFrame
        Regionalisation keys indexed by two-digit region (bus) number.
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

    if not merge_level:
        keep = ["LEVEL", "SECTOR"]
        drop = [x for x in df_region.columns.names if x not in keep]

        df_region.columns = df_region.columns.droplevel(drop).map("_".join)
        return df_region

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

    df_region_adj = df_region.mul(factors, axis="columns")
    df_region_adj = df_region_adj.T.groupby("SECTOR").sum().T

    return df_region_adj


def readjust_tennet_load(
    n: pypsa.Network,
    tennet_xlsx: str,
    refactor: dict | bool = False,
    scenario: str = "KM",
    year: int = 2050,
    regionalized: bool = True,
) -> pypsa.Network:
    """
    Replace NL electricity loads with TenneT's TSO/DSO demand profiles,
    regionalised by TenneT's keys.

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

    if regionalized:
        df_region = extract_regionalization(
            tennet_xlsx,
            scenario=scenario,
            year=year,
            filter={"CARRIER": ["Electricity"], "TYPE": ["Demand"]},
            merge_level=False,
        )

        # TODO Bug: Other_demand are in conflict, split indicate fully TSO, timeseries are in DSO, select DSO
        df_region = df_region.rename(columns={"TSO_Other_demand": "DSO_Other_demand"})

        for operator in ["TSO", "DSO"]:
            df1 = df_region.filter(like=operator).copy()
            df2 = df_profile.filter(like=operator).copy()

            columns = df1.columns.intersection(df2.columns)
            columns_missing = df1.columns.difference(df2.columns)

            logger.info(f"Missing columns: {columns_missing}")

            df1 = df1[columns]
            df2 = df2[columns]

            df_dynamic = -df2 @ df1.T
            df_dynamic = df_dynamic.loc[:, df_dynamic.sum() > 0]

            voltage = " low voltage" if operator == "DSO" else ""
            bus = df_dynamic.columns.astype(str)
            df_static = pd.DataFrame(
                {
                    "bus": "NL" + bus + "AC" + voltage,
                    "carrier": "electricity",
                },
                index="NL" + bus + "AC " + operator,
            )
            df_dynamic.columns = "NL" + bus + "AC " + operator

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
            voltage = " low voltage" if operator == "DSO" else ""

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
        "- Distributed using TenneT's factor."
    )

    return n


def readjust_tennet_storages(
    n: pypsa.Network,
    tennet_xlsx: str,
    carrier: str,
    battery_system: dict,
    scenario: str = "KM",
    year: int = 2050,
    regionalized: bool = True,
) -> pypsa.Network:
    """
    Set NL battery store and charger/discharger capacities and extendability
    from ``battery_system``, distributed with TenneT's regionalisation keys.

    Parameters
    ----------
    n : pypsa.Network
        Network containing the NL battery stores and links.
    tennet_xlsx : str
        Path to TenneT's Excel file.
    carrier: str
        Battery carrier name.
    battery_system : dict
        Battery settings with keys ``power_cap``, ``max_load`` and
        ``extendable``.
    scenario : str, default "KM"
        Scenario name.
    year : int, default 2050
        Target year.

    Returns
    -------
    pypsa.Network
        The modified network.
    """

    level = "DSO" if carrier == "home battery" else "TSO"

    if regionalized:
        factor = extract_regionalization(
            tennet_xlsx,
            scenario=scenario,
            year=year,
            filter={"SECTOR": ["Battery_system"]},
            merge_level=False,
        )[f"{level}_Battery_system"]

        index = factor.index
        df_sys = pd.DataFrame(
            {
                "factor": factor,
                "store_name": [f"NL{i}AC {carrier}-{year}" for i in index],
                "charger_name": [f"NL{i}AC {carrier} charger-{year}" for i in index],
                "discharger_name": [
                    f"NL{i}AC {carrier} discharger-{year}" for i in index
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

    return n


def readjust_tennet_renewables(
    n_spatial: pypsa.Network,
    n_values: pypsa.Network,
    tennet_xlsx: str,
    mapping_tyndp: dict[str, str],
    mapping_tennet: dict[str, str],
    scenario: str = "KM",
    year: int = 2050,
) -> pypsa.Network:
    """
    Replace NL renewable generators in ``n_spatial`` with those of ``n_values``,
    distributed across NL regions using TenneT's supply regionalisation keys.

    Parameters
    ----------
    n_spatial : pypsa.Network
        Spatial network whose renewable generators are replaced.
    n_values : pypsa.Network
        Aggregated network providing capacities and profiles.
    tennet_xlsx : str
        Path to TenneT's Excel file.
    mapping_tyndp : dict[str, str]
        Mapping from TYNDP carriers to spatial carriers; the latter are dropped.
    mapping_tennet : dict[str, str]
        Mapping from TYNDP carriers to TenneT supply sectors.
    scenario : str, default "KM"
        Scenario name.
    year : int, default 2050
        Target year.

    Returns
    -------
    pypsa.Network
        Copy of ``n_spatial`` with the redistributed renewable generators.
    """

    df_region = extract_regionalization(
        tennet_xlsx,
        scenario=scenario,
        year=year,
        filter={"TYPE": ["Supply"]},
        merge_level=True,
    )

    m = n_spatial.copy()

    # drop all original generators
    carrier_drop = [c for c in mapping_tyndp.values() if c]
    index_drop = m.generators[m.generators.carrier.isin(carrier_drop)].index

    m.remove("Generator", index_drop)

    for tyndp_c, tennet_c in mapping_tennet.items():
        df_values = n_values.generators[n_values.generators.carrier == tyndp_c]
        df_values_p = n_values.generators_t.p_max_pu[df_values.index]

        factor = df_region[tennet_c]

        # --- expansion ---
        len_values = len(df_values)
        len_spatial = len(factor)

        df = df_values.loc[df_values.index.repeat(len_spatial)].copy()

        df["weight"] = np.tile(factor, len_values)
        num_cols = df.columns.intersection(WEIGHTING_COLS)
        df[num_cols] = df[num_cols].mul(df["weight"], axis=0)
        df["bus"] = [f"NL{i}AC" for i in factor.index]
        df.index = [f"NL{i}AC 0 {tyndp_c}-{year}" for i in factor.index]

        # Set the p_max_pu the same throughout the region.
        df_spatial_p = df_values_p[df_values.index.repeat(len_spatial)].copy()
        df_spatial_p.columns = [f"NL{i}AC 0 {tyndp_c}-{year}" for i in factor.index]

        # Filter generators with 0 p_nom
        df = df[df["p_nom"] > 0]
        p_max_pu = df_spatial_p[df.index]

        m.add("Generator", df.index, **df)
        m.generators_t.p_max_pu[df.index] = p_max_pu

    logger.info(
        "Readjust renewables:\n"
        "- Total renewables capacity in NL to be the same as Open-TYNDP,\n"
        "- Distributed using TenneT's factor."
    )

    return m


def group_extendable_carriers(
    n: pypsa.Network,
    extendable_carriers: list[str],
    countries: list[str] = ["NL"],
) -> pypsa.Network:
    """
    Make renewable generators in the given countries extendable, moving their
    existing capacity per carrier into ``p_nom_group``.

    Parameters
    ----------
    n : pypsa.Network
        Network whose generators are modified.
    res_carrier : list[str]
        Renewable carriers to make extendable.
    min_ext_factor : float


    Returns
    -------
    pypsa.Network
        The modified network.
    """

    # Netherland Focus
    buses_idx_nl = n.buses.index[n.buses.country.isin(countries)]

    for name, carriers in extendable_carriers.items():
        attr = "e" if name == "Store" else "p"
        c = n.components[name]

        if name in n.branch_components:
            mask = c.static.bus1.isin(buses_idx_nl)
        else:
            mask = c.static.bus.isin(buses_idx_nl)
        idx_nl = c.static.index[c.static.carrier.isin(carriers) & mask]

        c.static.loc[idx_nl, f"{attr}_nom_extendable"] = True
        c.static.loc[idx_nl, f"{attr}_nom_group"] = (
            c.static.loc[idx_nl].groupby("carrier")[f"{attr}_nom_min"].transform("sum")
        )

        c.static.loc[idx_nl, f"{attr}_nom"] = 0
        c.static.loc[idx_nl, f"{attr}_nom_min"] = 0

    return n


def globalize_technology(
    n: pypsa.Network,
    carriers: list,
    regionalize: bool = True,
) -> pypsa.Network:
    """
    Extend the geographical distribution of selected technologies by adding
    links to countries where they are currently absent.

    New links inherit the configuration of existing links of the same carrier.
    Therefore, each technology must already be present in at least one country.

    Parameters
    ----------
    n : pypsa.Network
        Network to which the missing technology links are added.
    carriers : list of str
        Link carriers to distribute across all eligible countries.

    Returns
    -------
    pypsa.Network
        The modified network.
    """
    m = n.copy()

    for carrier in carriers:
        df_carrier = n.links[n.links.carrier == carrier]

        bus_carrier = {}
        for col in df_carrier.columns:
            if col.startswith("bus"):
                mapped = df_carrier[col].map(n.buses.carrier).dropna()
                if not mapped.empty:
                    bus_carrier[col] = mapped.mode().iloc[0]

        if carrier == "H2 Electrolysis":
            bus_col = "bus0"
            carrier_col = "bus1"
        else:
            bus_col = "bus1"
            carrier_col = "bus0"

        bus_without_carrier = n.buses.index[
            n.buses.carrier == bus_carrier[bus_col]
        ].difference(df_carrier[bus_col])

        df = pd.DataFrame(
            {
                bus_col: bus_without_carrier,
                "p_nom": 0,
                "p_nom_min": 0,
                "p_nom_max": np.inf,
                "p_nom_group": np.nan,
            }
        )

        # Set the complementary bus where required
        if carrier in ["H2 Electrolysis", "h2-ccgt", "h2-fuel-cell"]:
            df[carrier_col] = df[bus_col].map(n.buses.country) + " H2"

            if regionalize:
                nl_index = df.index[df[bus_col].map(n.buses.country) == "NL"]
                df.loc[nl_index, carrier_col] = df.loc[nl_index, bus_col] + " H2"

        df = df.reindex(columns=n.links.columns).fillna(df_carrier.mode().iloc[0])

        df["name"] = (
            df[bus_col] + f" {carrier}-" + df["build_year"].astype(int).astype(str)
        )

        df = df.set_index("name")

        m.add("Link", df.index, **df)

    return m


def make_technologies_expandable(
    n: pypsa.Network,
    extendable_carriers: dict,
    min_ext_factor: float,
) -> pypsa.Network:
    """

    Enable capacity expansion for selected technologies and scale their minimum nominal capacities.

    Parameters
    ----------
    n : pypsa.Network
        Network to modify.
    extendable_carriers : dict
        Mapping of component names to lists of expandable carrier names.
    min_ext_factor : float
        Factor by which minimum nominal capacities are scaled.

    Returns
    -------
    pypsa.Network
        The modified network.
    """
    for name, carriers in extendable_carriers.items():
        attr = "e" if name == "Store" else "p"
        c = n.components[name]
        c.static.loc[c.static.carrier.isin(carriers), f"{attr}_nom_extendable"] = True
        c.static.loc[c.static.carrier.isin(carriers), f"{attr}_nom_min"] *= (
            min_ext_factor
        )

    return n


def aggregate_buses(n, countries=["NL"], carriers=["AC", "low voltage", "H2"]):

    # Create mapping to replace buses
    df = n.buses.loc[
        n.buses.country.isin(countries) & n.buses.carrier.isin(carriers),
        ["carrier", "country", "x", "y"],
    ].copy()

    suffix = df.carrier.isin(["AC", "low voltage"])
    df["location"] = df.country + np.where(suffix, "00", "")
    df["new_name"] = df.location + np.where(df.carrier.eq("AC"), "", " " + df.carrier)

    # Replace buses with mapping
    for c in n.components:
        bus_cols = [col for col in c.static.columns if "bus" in col.lower()]
        if not bus_cols:
            continue

        c.static.loc[:, bus_cols] = c.static.loc[:, bus_cols].replace(df.new_name)

    # Drop old buses
    n.remove("Bus", df.index)

    # Create buses
    new_buses = df.groupby("new_name").agg(
        lambda x: (
            x.mean()
            if pd.api.types.is_numeric_dtype(x)
            else x.mode().iloc[0]
            if not x.mode().empty
            else np.nan
        )
    )
    n.add("Bus", new_buses.index, **new_buses)


def prepare_bidding_zones(n, config):
    """
    (Workflow extracted from simplify_sb_network.py)
    """
    if config["isie_workflow"]["regionalize"]:
        aggregate_buses(n, countries=["NL"])

    # Make DC and DC_OH links uni-directional
    make_links_unidirectional(n, carrier=("DC", "DC_OH"))

    # Extend primary fuel sources capacity
    tyndp_conventional_carriers = config["electricity"]["tyndp_conventional_carriers"]
    extend_primary_fuel_sources(n, tyndp_conventional_carriers)

    # Fix optimal capacities from scenario building
    n.optimize.fix_optimal_capacities()

    hurdle_costs = config["cba"]["hurdle_costs"]

    # Rename offshore link carriers and buses
    merge_offshore_hub_carriers(n)

    n.links.loc[n.links.carrier == "DC", "marginal_cost"] = hurdle_costs
    logger.info(f"Applied hurdle costs of {hurdle_costs} EUR/MWh to DC links")

    # merge low voltage to market node
    move_bus_carrier_and_cleanup(n, from_carrier="low voltage")

    return

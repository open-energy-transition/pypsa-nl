# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
# SPDX-FileCopyrightText: Open Energy Transition gGmbH
#
# SPDX-License-Identifier: MIT
"""Regionalize the Netherlands in an Open-TYNDP network using a spatially resolved PyPSA-Eur network."""

import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pypsa
from packaging.version import Version, parse

logger = logging.getLogger(__name__)


@contextmanager
def suppress_logging(logger_name: str, level: int = logging.ERROR) -> Iterator[None]:
    """
    Temporarily raise the level of a logger within a context.

    Parameters
    ----------
    logger_name : str
        Name of the logger to adjust.
    level : int, default logging.ERROR
        Logging level applied inside the context.

    Returns
    -------
    Iterator[None]
        Context manager yielding control while the logger level is raised.
    """
    logger = logging.getLogger(logger_name)
    old_level = logger.level

    logger.setLevel(level)
    try:
        yield
    finally:
        logger.setLevel(old_level)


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
    "other-non-res-gas-conv-old1",
    "other-non-res-gas-conv-old2",
    "other-non-res-gas-ccgt-old1",
    "other-non-res-gas-ccgt-old2",
    "other-non-res-gas-ccgt-ccs",
    "other-non-res-gas-ocgt-old",
    "other-res-biomass",
    "H2 Electrolysis",
    "SMR CC",
    "h2-fuel-cell",
    "other-non-res-h2-ccgt",
    "h2-ocgt",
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

RES_TYNDP_MAPPING = {
    "hydro-ror": "ror",
    "onwind": "onwind",
    "solar-pv-utility": "solar",
    "solar-pv-rooftop": "solar rooftop",
    "offwind-r": "offwind-dc",
}

STORE_TYNDP_MAPPING = {
    "battery": "battery",
    "home battery": "home battery",
    "Storage_Daily": "H2 Store",
    "Storage_Monthly": "H2 Store",
}


# TODO: remove this after pypsa version is higher than 1.4.0
def rename_component_names_new_version(self: Any, **kwargs: str) -> None:
    """
    Rename component names and update all cross-references in the network.

    Backport of `Components.rename_component_names` for pypsa versions up to 1.4.0.

    Parameters
    ----------
    self : pypsa.components.Components
        Component container whose names are renamed.
    **kwargs : str
        Mapping of old names to new names.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If any new name is not a string.

    Examples
    --------
    Define some network
    >>> n = pypsa.Network()
    >>> n.add("Bus", ["bus1"])
    >>> n.add("Generator", ["gen1"], bus="bus1")
    >>> c = n.c.buses

    Now rename the bus

    >>> c.rename_component_names(bus1="bus2")

    Which updates the bus components

    >>> c.static.index
    Index(['bus2'], dtype='str', name='name')

    and all references in the network

    >>> n.generators.bus
    name
    gen1    bus2
    Name: bus, dtype: object

    """
    if not all(isinstance(v, str) for v in kwargs.values()):
        msg = "New names must be strings."
        raise ValueError(msg)

    # Rename component name definitions
    self.static = self.static.rename(index=kwargs)
    for k, v in self.dynamic.items():  # Modify in place
        self.dynamic[k] = v.rename(columns=kwargs)

    # Rename cross references in network
    col_name = self.name.lower()  # TODO: Generalize
    re_cols = re.compile(rf"{col_name}\d*")
    for component in self.n.components:
        cols = [c for c in component.static.columns if re_cols.fullmatch(c)]
        if cols and not component.static.empty:
            component.static[cols] = component.static[cols].replace(kwargs)


def rename_buses_to_tyndp(n: pypsa.Network) -> None:
    """
    Rename buses and all components referencing them to the Open-TYNDP naming convention in place.

    Parameters
    ----------
    n : pypsa.Network
        Network whose buses and component names are renamed.

    Returns
    -------
    None
    """
    # Manual renaming
    dict_rename = {
        "BEAC": "BE00",
        "DEAC": "DE00",
        "DKAC": "DKW1",
        "GBAC": "GB00",
        "NOAC": "NOS2",
        "BEAC H2": "BEh2",
        "DEAC H2": "DEh2",
        "DKAC H2": "DKh2",
        "GBAC H2": "GBh2",
        "NOAC H2": "NOh2",
    }

    # Automated renaming
    dict_rename.update(
        {
            i: i.replace("AC", "").replace(" low voltage", "RETE").replace(" H2", "h2")
            for i in n.buses.index
            if i not in dict_rename
        }
    )

    n.components["Bus"].rename_component_names(**dict_rename)
    n.buses["location"] = (
        n.buses["location"].map(dict_rename).fillna(n.buses["location"])
    )

    for component in n.all_components:
        rename = {
            name: name.replace(old, new)
            for name in n.components[component].names
            for old, new in dict_rename.items()
            if old in name
        }

        if rename:
            if parse(pypsa.__version__) > Version("1.4.0"):
                n.components[component].rename_component_names(**rename)
            else:
                rename_component_names_new_version(n.components[component], **rename)


def move_buses_inland(n: pypsa.Network, gdf_path: str | Path) -> None:
    """
    Move Dutch bus coordinates in place to the centroids of their onshore regions.

    Parameters
    ----------
    n : pypsa.Network
        Network whose bus coordinates are updated.
    gdf_path : str | Path
        Path to the onshore regions file readable by geopandas.

    Returns
    -------
    None
    """
    gdf = (
        gpd.read_file(gdf_path)
        .loc[lambda df: df["name"].str.contains("NL", na=False)]
        .assign(
            name=lambda df: df["name"].str.replace("AC", "", regex=False),
            x=lambda df: df.geometry.centroid.x,
            y=lambda df: df.geometry.centroid.y,
        )
        .set_index("name")
    )

    mask = n.buses["location"].isin(gdf.index)

    n.buses.loc[mask, ["x", "y"]] = (
        n.buses.loc[mask, "location"]
        .map(gdf[["x", "y"]].to_dict("index"))
        .apply(pd.Series)
        .to_numpy()
    )


def keep_country(
    n: pypsa.Network,
    countries: list[str],
    include_neighbours: bool = False,
) -> pypsa.Network:
    """
    Keep only the specified countries in the network.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network to trim.
    countries : list[str]
        List of countries to keep.
    include_neighbours : bool, default False
        Whether to keep neighbouring buses that are still connected to the
        retained network.

    Returns
    -------
    pypsa.Network
        A copy of the network containing only the selected countries.
    """
    m = n.copy()

    keep_buses = m.buses[m.buses.country.isin(countries)].index

    # Remove all components not connected to those buses
    for c in m.components:
        bus_cols = c.static.columns[c.static.columns.str.startswith("bus")]
        if len(bus_cols) == 0:
            continue

        mask = c.static[bus_cols].isin(keep_buses).any(axis=1)
        if mask.any():
            m.remove(c.name, c.static.index[~mask])

    # Finally remove the buses not connected to anything
    if include_neighbours:
        drop_buses = set(m.buses.index)

        for c in m.components:
            if c.name in ["Line", "Link"]:
                bus_cols = c.static.columns[c.static.columns.str.startswith("bus")]
                used_buses = pd.unique(c.static[bus_cols].values.ravel())
                drop_buses -= set(used_buses)

    else:
        drop_buses = m.buses[~m.buses.country.isin(countries)].index

    m.remove("Bus", list(drop_buses))

    return m


def drop_buses_component(
    n: pypsa.Network,
    drop_buses: list[str] | pd.Index,
    keep: list[str] = [],
) -> None:
    """
    Remove buses and all components connected to them in place.

    Parameters
    ----------
    n : pypsa.Network
        Network to modify.
    drop_buses : list[str] | pd.Index
        Buses to remove.
    keep : list[str], default []
        Component names protected from removal even if connected to dropped buses.

    Returns
    -------
    None
    """
    # Remove all components connected to those buses
    for c in n.components:
        bus_cols = c.static.columns[c.static.columns.str.startswith("bus")]
        if len(bus_cols) == 0:
            continue

        touches_drop = c.static[bus_cols].isin(drop_buses).any(axis=1)
        protected = c.static.index.isin(keep)
        mask = touches_drop & ~protected
        if mask.any():
            n.remove(c.name, c.static.index[mask])

    # Finally remove the buses themselves
    n.remove("Bus", drop_buses)


def get_international_connection(
    n: pypsa.Network,
    country: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Extract international transmission connections for a given country.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network to inspect.
    country : str
        Country code to filter international connections.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        - DataFrame with international line and link connections.
        - Series with aggregated nominal power across the foreign country.
    """
    # Buses in the selected country
    buses = n.buses.index[n.buses.country == country]

    df = pd.DataFrame()

    for c in n.components[["Line", "Link"]]:
        if c.name == "Line":
            attr = "s"
            carrier = "AC"
        else:
            attr = "p"
            carrier = "DC"

        mask0 = c.static.bus0.isin(buses)
        mask1 = c.static.bus1.isin(buses)
        mask = (c.static.carrier == carrier) & (mask0 ^ mask1)

        out = c.static.loc[mask].copy()

        # Pick the "other" bus (the one NOT in the country)
        other_bus = out.bus0.where(~mask0[mask], out.bus1)

        # Map to country via n.buses
        out["comp"] = c.name

        # Aligning differences between lines, uni- and bidirection linkss
        if c.name == "Line":
            out["pu"] = out["s_max_pu"]
        else:
            out["pu"] = (out["p_max_pu"] - out["p_min_pu"]) / 2

        out["nom"] = out[f"{attr}_nom"]
        out["country"] = other_bus.map(n.buses.country)
        out["nom_pu"] = out["nom"] * out["pu"]

        df = pd.concat([df, out[["comp", "country", "nom", "nom_pu"]]])

    w = df.groupby("country")["nom_pu"].sum()

    return df, w


def adjust_international_connection(
    n_spatial: pypsa.Network,
    n_values: pypsa.Network,
) -> None:
    """
    Scale international connections of the spatial network in place to match aggregated values.

    Scaled lines and links are made extendable and lines get `s_max_pu` set to 1.

    Parameters
    ----------
    n_spatial : pypsa.Network
        The spatially resolved network whose capacities should be adjusted.
    n_values : pypsa.Network
        The aggregated reference network used for scaling.

    Returns
    -------
    None
    """
    _, w_values = get_international_connection(n_values, "NL")
    df, w_spatial = get_international_connection(n_spatial, "NL")

    country_w = (w_values / w_spatial).dropna()
    for country, w in country_w.items():
        link_idx = df[(df.comp == "Link") & (df.country == country)].index
        n_spatial.links.loc[link_idx, ["p_nom", "p_nom_max"]] *= w
        n_spatial.links.loc[link_idx, "p_nom_extendable"] = True

        line_idx = df[(df.comp == "Line") & (df.country == country)].index
        n_spatial.lines.loc[line_idx, ["s_nom", "s_nom_max"]] *= w
        n_spatial.lines.loc[line_idx, "s_max_pu"] = 1.0
        n_spatial.lines.loc[line_idx, "s_nom_extendable"] = True


def readjust_renewables(
    n_spatial: pypsa.Network,
    n_values: pypsa.Network,
) -> pypsa.Network:
    """
    Redistribute aggregated renewable generators from `n_values` across the spatial layout of `n_spatial`.

    Carriers are mapped via `RES_TYNDP_MAPPING` and zero-capacity generators are removed from `n_values` in place.

    Parameters
    ----------
    n_spatial : pypsa.Network
        Spatial network providing generator locations, capacities, and profiles.
    n_values : pypsa.Network
        Aggregated network providing renewable capacities and time series.

    Returns
    -------
    pypsa.Network
        Copy of `n_spatial` with redistributed renewable generators from `n_values`.
    """

    m = n_spatial.copy()

    # drop all original generators
    carrier_drop = [c for c in RES_TYNDP_MAPPING.values() if c]
    index_drop = m.generators[m.generators.carrier.isin(carrier_drop)].index

    m.remove("Generator", index_drop)

    # drop empty generators
    index_drop = n_values.generators.index[n_values.generators.p_nom == 0]
    n_values.remove("Generator", index_drop)

    for tyndp_c, pypsa_c in RES_TYNDP_MAPPING.items():
        df_values = n_values.generators[n_values.generators.carrier == tyndp_c]
        df_values_p = n_values.generators_t.p_max_pu[df_values.index]
        df_spatial = n_spatial.generators[n_spatial.generators.carrier == pypsa_c][
            ["bus", "p_nom_max"]
        ].copy()
        df_spatial_p = n_spatial.generators_t.p_max_pu[df_spatial.index]

        if df_values.empty or df_spatial.empty:
            continue

        # compute weights
        df_spatial["weight"] = df_spatial["p_nom_max"] / df_spatial["p_nom_max"].sum()

        # Align index and column naming
        df_spatial.index = df_spatial.index.str.replace(
            "AC", "", regex=False
        ).str.replace(pypsa_c, tyndp_c, regex=False)

        df_spatial_p.columns = df_spatial_p.columns.str.replace(
            "AC", "", regex=False
        ).str.replace(pypsa_c, tyndp_c, regex=False)

        # --- expansion ---
        len_values = len(df_values)
        len_spatial = len(df_spatial)

        df = df_values.loc[df_values.index.repeat(len_spatial)].copy()

        # assign new index (pypsa index repeated per tyndp row)
        df.index = np.tile(df_spatial.index, len_values)

        # attach weights
        df["weight"] = np.tile(df_spatial["weight"].values, len_values)
        num_cols = df.columns.intersection(WEIGHTING_COLS)
        df[num_cols] = df[num_cols].mul(df["weight"], axis=0)
        df = df.drop(columns="weight")

        # replace default bus with the original
        df["bus"] = df_spatial["bus"]

        weightings = n_values.snapshot_weightings.generators
        p_max_pu_weight = (weightings @ df_values_p * df_values["p_nom"]).sum() / (
            weightings @ df_spatial_p * df["p_nom"]
        ).sum()
        p_max_pu = df_spatial_p * p_max_pu_weight

        m.add("Generator", df.index, **df)
        m.generators_t.p_max_pu[df.index] = p_max_pu

    logger.info(
        "Readjust renewables:\n"
        "- Total renewables capacity in NL to be the same as Open-TYNDP,\n"
        "- Distributed using PyPSA-Eur electricity load demand."
    )

    return m


def add_h2_storages(
    n_spatial: pypsa.Network,
    n_values: pypsa.Network,
) -> pypsa.Network:
    """
    Redistribute aggregated storages from `n_values` across the spatial layout of `n_spatial`.

    Parameters
    ----------
    n_spatial : pypsa.Network
        Spatial network providing storage locations and capacities.
    n_values : pypsa.Network
        Aggregated network providing storage capacities and time series.

    Returns
    -------
    pypsa.Network
        Copy of `n_spatial` with redistributed storage from `n_values`.
    """
    store_tyndp_mapping = {
        "Storage_Daily": {"tyndp_c": "H2 tank-storage", "pypsa_c": "H2 Store"},
        "Storage_Monthly": {"tyndp_c": "H2 cavern-storage", "pypsa_c": "H2 Store"},
    }

    m = n_spatial.copy()

    # drop all original stores
    carrier_drop = [v["pypsa_c"] for v in store_tyndp_mapping.values()]
    store_drop = m.stores[m.stores.carrier.isin(carrier_drop)]

    m.remove("Store", store_drop.index)
    log_map = ""

    for name, carrier in store_tyndp_mapping.items():
        tyndp_c = carrier["tyndp_c"]
        pypsa_c = carrier["pypsa_c"]
        log_map += f"- {tyndp_c}: {pypsa_c}\n"

        # Use Netherland Cavern storage
        df_values = n_values.stores[n_values.stores.carrier == tyndp_c]
        df_spatial = n_spatial.stores[n_spatial.stores.carrier == pypsa_c].copy()

        # compute weights
        weight = df_spatial["e_nom_max"].replace(np.inf, 0)
        df_spatial["weight"] = weight / weight.sum()

        # align index naming
        df_spatial.index = df_spatial.index.str.replace(pypsa_c, name, regex=False)

        # --- expansion ---
        len_values = len(df_values)
        len_spatial = len(df_spatial)

        df = df_values.loc[df_values.index.repeat(len_spatial)].copy()

        # assign new index (pypsa index repeated per tyndp row)
        df.index = np.tile(df_spatial.index, len_values)

        # attach weights (correct alignment!)
        df["weight"] = np.tile(df_spatial["weight"].values, len_values)
        num_cols = df.columns.intersection(WEIGHTING_COLS)
        df[num_cols] = df[num_cols].mul(df["weight"], axis=0)
        df = df.drop(columns="weight")

        # replace default bus with the original
        df["bus"] = df_spatial["bus"] + " " + name
        df_store = df.copy()

        # Add buses
        df_values = n_values.buses[n_values.buses.carrier == tyndp_c]

        df = df_values.loc[df_values.index.repeat(len_spatial)].copy()
        df_store.index = df_store.index.str.replace("Store", name, regex=False)
        df.index = df_store.index.str.replace(r"-\d{4}", "", regex=True)

        df["x"] = n_spatial.buses.loc[df_spatial["bus"], "x"].values
        df["y"] = n_spatial.buses.loc[df_spatial["bus"], "x"].values

        if name == "Storage_Monthly":
            df = df.loc[(df_store["e_nom"] > 0).values]

        m.add("Bus", df.index, **df)

        # Add charger and discharger
        for c in ["charger", "discharger"]:
            df_values = n_values.links[n_values.links.carrier == tyndp_c + f" {c}"]

            df = df_values.loc[df_values.index.repeat(len_spatial)].copy()
            df.index = df_store.index.str.replace("Store", name, regex=False)
            df["bus0"] = (
                df_store["bus"].values
                if c == "discharger"
                else df_spatial["bus"].values
            )
            df["bus1"] = (
                df_store["bus"].values if c == "charger" else df_spatial["bus"].values
            )

            df["weight"] = np.tile(df_spatial["weight"].values, len_values)
            num_cols = df.columns.intersection(WEIGHTING_COLS)
            df[num_cols] = df[num_cols].mul(df["weight"], axis=0)
            df = df.drop(columns="weight")

            if name == "Storage_Monthly":
                df = df[df["p_nom"] > 0]
            elif name == "Storage_Daily":
                df["p_nom_extendable"] = True
                df["p_nom"] = 0
                df["p_nom_min"] = 0

            m.add("Link", df.index, **df)

        # Add storage
        if name == "Storage_Monthly":
            df_store = df_store[df_store["e_nom"] > 0]
        elif name == "Storage_Daily":
            df_store["e_nom_group"] = df_store["e_nom"].sum()
            df_store["e_nom_extendable"] = True
            df_store["e_nom"] = 0
            df_store["e_nom_min"] = 0

        m.add("Store", df_store.index, **df_store)

    logger.info(
        "Readjust storages:\n"
        "- Total storages in NL to be the same as Open-TYNDP.\n"
        f"- Distributed by the following carriers:\n{log_map}"
    )

    return m


def retrieve_electricity_weighting(n: pypsa.Network) -> pd.Series:
    """
    Compute the share of weighted electricity demand per bus location.

    Parameters
    ----------
    n : pypsa.Network
        Network providing electricity loads and snapshot weightings.

    Returns
    -------
    pd.Series
        Normalised electricity demand indexed by bus location.
    """
    df_elec = n.loads[(n.loads.carrier == "electricity")].copy()
    df_elec.p_set = n.snapshot_weightings.objective @ n.loads_t.p_set[df_elec.index]
    df_elec.index = df_elec.bus.map(n.buses.location)
    df_elec = df_elec.groupby(df_elec.index)["p_set"].sum()

    return df_elec / df_elec.sum()


def attach_h2_exogenous_demand(
    n_spatial: pypsa.Network,
    n_values: pypsa.Network,
) -> pypsa.Network:
    """
    Attach exogenous hydrogen demand to the spatial network in place.

    The demand is distributed across spatial H2 buses according to electricity demand weightings of `n_spatial`.

    Parameters
    ----------
    n_spatial : pypsa.Network
        Spatial network to receive the H2 demand.
    n_values : pypsa.Network
        Aggregated network providing H2 exogenous demand profiles.

    Returns
    -------
    pypsa.Network
        The spatial network with added H2 exogenous demand.
    """
    # Extract the weightings of electricity demand to distribute H2 demand
    weightings = retrieve_electricity_weighting(n_spatial)

    # Multiply H2 demand from n_values
    df_spatial = n_spatial.buses[n_spatial.buses.carrier == "H2"]
    df = n_values.loads[n_values.loads.carrier == "H2 exogenous demand"]
    df = df.loc[df.index.repeat(len(df_spatial))].copy()
    df.bus = df_spatial.index

    # Set the index to location to be aligned with the weightings
    p_set = n_values.loads_t.p_set[df.index]
    df.index = df.bus.map(df_spatial.location)
    p_set.columns = df.index
    p_set *= weightings

    # Add the suffix "H2 exogenous demand"
    df.index += " " + "H2 exogenous demand"
    p_set.columns += " " + "H2 exogenous demand"

    n_spatial.add("Load", df.index, **df)
    n_spatial.loads_t.p_set[df.index] = p_set

    logger.info(
        "Readjust h2 exogenous demand:\n"
        "- Total h2 exogenous demand in NL to be the same as Open-TYNDP,\n"
        "- Distributed using PyPSA-Eur electricity load demand."
    )

    return n_spatial


def distribute_conventionals(
    n_spatial: pypsa.Network,
    n_values: pypsa.Network,
) -> pypsa.Network:
    """
    Redistribute aggregated conventional links from `n_values` across the AC buses of `n_spatial`.

    Original `PYPSA_TECH` links are dropped and `TYNDP_TECH` capacities are imposed via `p_nom_group` on extendable links.

    Parameters
    ----------
    n_spatial : pypsa.Network
        Spatial network providing AC bus locations.
    n_values : pypsa.Network
        Aggregated network providing onshore conventional link capacities.

    Returns
    -------
    pypsa.Network
        Copy of `n_spatial` with redistributed conventional links from `n_values`.
    """

    m = n_spatial.copy()
    # drop all original links
    carrier_drop = [c for c in PYPSA_TECH if c]
    index_drop = m.links[m.links.carrier.isin(carrier_drop)].index

    m.remove("Link", index_drop)

    df_all = pd.DataFrame()

    for carrier in TYNDP_TECH:
        df_values = n_values.links[
            (n_values.links.carrier == carrier)
            & (n_values.links.bus0.map(n_values.buses.category) != "offshore")
            & (n_values.links.bus1.map(n_values.buses.category) != "offshore")
        ]
        if df_values.empty:
            continue

        year = df_values["build_year"].max()

        bus_index = n_spatial.buses[n_spatial.buses.carrier == "AC"].index
        name_index = [f"{bus} {carrier}-{year}" for bus in bus_index]
        df_spatial = pd.DataFrame({"bus": bus_index, "p_nom": 0.0}, index=name_index)

        len_values = len(df_values)
        len_spatial = len(name_index)

        df = df_values.loc[df_values.index.repeat(len_spatial)].copy()
        df_spatial = df_spatial.loc[np.tile(name_index, len_values)].copy()

        # assign new index (pypsa index repeated per tyndp row)
        if len_values > 1:
            for v in range(len_values):
                s_tyndp_sub = df_values.iloc[v]
                name = s_tyndp_sub.name
                name = name.replace(f"{s_tyndp_sub.bus1}-", "").replace(
                    f"{s_tyndp_sub.build_year}-", ""
                )
                range_index = [s + len_spatial * v for s in range(len_spatial)]

                new_index = df_spatial.index.to_numpy(copy=True)
                new_index[range_index] = [
                    x.replace(carrier, name) for x in new_index[range_index]
                ]
                df_spatial.index = new_index

        # use p_nom_group to distribute capacity of TYNDP technologies
        df["p_nom_group"] = df["p_nom"]
        df["p_nom"] = 0
        df["p_nom_min"] = 0
        df["p_nom_extendable"] = True

        df.index = df_spatial.index

        if carrier in ["h2-ccgt", "h2-ocgt", "h2-fuel-cell"]:
            df["bus0"] = df_spatial["bus"] + "h2"
            df["bus1"] = df_spatial["bus"]
        elif carrier == "H2 Electrolysis":
            df["bus0"] = df_spatial["bus"]
            df["bus1"] = df_spatial["bus"] + "h2"
        elif carrier == "SMR CC":
            df["bus1"] = df_spatial["bus"] + "h2"
        else:
            df["bus1"] = df_spatial["bus"]

        df_all = pd.concat([df_all, df])

    m.add("Link", df_all.index, **df_all)

    logger.info(
        "Readjust conventionals:\n"
        "- Total conventionals capacity in NL to be the same as Open-TYNDP,\n"
        f"- Distributed by the following carriers:{'\n-'.join(df_all.carrier.unique())}"
    )

    return m


def merge_network(
    n_main: pypsa.Network, n_add: pypsa.Network, include_log: bool = False
) -> pypsa.Network:
    """
    Merge `n_add` into `n_main`, dropping overlapping components from `n_add` in place first.

    Parameters
    ----------
    n_main : pypsa.Network
        Network whose components take precedence.
    n_add : pypsa.Network
        Network merged into `n_main`.
    include_log : bool, default False
        Whether to log a warning for removed overlapping components.

    Returns
    -------
    pypsa.Network
        Merged network.
    """
    for component in n_main.all_components:
        if component in n_add.all_components:
            idx1 = n_main.components[component].static.index
            idx2 = n_add.components[component].static.index

            overlap = idx1.intersection(idx2)

            if include_log and len(overlap) > 0:
                logger.warning(f"Removing the following {component}", overlap.tolist())

            n_add.remove(component, overlap)

    return n_main.merge(n_add)


def adjust_offshore_connection(
    n: pypsa.Network, n_int: pypsa.Network, mapping_path: str | Path
) -> pypsa.Network:
    """
    Reconnect Dutch offshore buses of `n_int` to spatial onshore buses and merge them into `n`.

    Parameters
    ----------
    n : pypsa.Network
        Spatial network receiving the offshore components.
    n_int : pypsa.Network
        Aggregated Dutch network providing offshore buses and links.
    mapping_path : str | Path
        CSV indexed by `name` with columns `bus1`, `drop`, `x` and `y`.

    Returns
    -------
    pypsa.Network
        Merged network with reconnected offshore components.
    """
    n_off = n_int.copy()
    df_mapping = pd.read_csv(mapping_path, index_col="name")

    # TODO: for North Sea unbuilt wind nodes, connect them to NL06 as a placeholder
    df_mapping["bus1"] = df_mapping["bus1"].fillna("NL06")

    # Extend mapping to include hydrogen buses
    df_mapping_h2 = df_mapping.rename(index=lambda x: x.replace("_", "h2_", 1)).assign(
        bus1=lambda df: df["bus1"] + "h2"
    )
    df_mapping = pd.concat([df_mapping, df_mapping_h2])

    # # Drop some buses
    drop_buses = df_mapping.index[df_mapping["drop"]]
    drop_buses_component(n_off, drop_buses)

    # Filter actually existing buses
    exist = n_off.buses.index.intersection(df_mapping.index)
    df_mapping = df_mapping.loc[exist]

    # Readjust the coordinates
    n_off.buses.loc[df_mapping.index, ["x", "y"]] = df_mapping[["x", "y"]]

    # Readjust end point connections and drop them
    for bus, country_bus in [("bus0", "bus1"), ("bus1", "bus0")]:
        mask = n_off.links[bus].isin(df_mapping.index) & n_off.links[country_bus].isin(
            ["NL00", "NLh2"]
        )
        n_off.links.loc[mask, country_bus] = n_off.links.loc[mask, bus].map(
            df_mapping.bus1
        )

    drop_buses = n_off.buses.index.difference(df_mapping.index)
    drop_buses_component(n_off, drop_buses)

    return merge_network(n, n_off)


def main(n: pypsa.Network, inputs: Any) -> tuple[pypsa.Network, pd.DataFrame]:
    """
    Replace the Netherlands in `n` with a regionalized PyPSA-Eur representation scaled to Open-TYNDP values.

    Dutch buses and their components are removed from `n` in place.

    Parameters
    ----------
    n : pypsa.Network
        Open-TYNDP network containing the aggregated Netherlands.
    inputs : snakemake.io.InputFiles
        Snakemake inputs using keys `network_nl`, `onshore_regions` and `offshore_mapping_netherlands`.

    Returns
    -------
    tuple[pypsa.Network, pd.DataFrame]
        - Merged network with the regionalized Netherlands.
        - Dutch demand side response generators of the aggregated network.
    """
    nl = pypsa.Network(inputs.network_nl)

    nl = keep_country(nl, ["NL"])

    # Readjust naming convention to suit Open-TYNDP
    rename_buses_to_tyndp(nl)

    # # Move the bus coordinates to center on the land
    move_buses_inland(nl, gdf_path=inputs.onshore_regions)

    n_ext = keep_country(n, ["NL"], include_neighbours=True)
    n_int = keep_country(n, ["NL"])
    adjust_international_connection(nl, n_ext)

    nl = readjust_renewables(nl, n_int)
    nl = add_h2_storages(nl, n_int)

    nl = attach_h2_exogenous_demand(nl, n_int)

    drop_buses = n.buses[n.buses.country.isin(["NL"])].index
    drop_buses_component(n, drop_buses)

    # TODO: Drop EV batteries, distribute Vehicles and Prosumers (relevant in non TenneT assumptions)

    # Suppressed warnings because networks are not yet merged
    with suppress_logging("pypsa"):
        nl = distribute_conventionals(nl, n_int)
        nl = adjust_offshore_connection(
            nl, n_int, mapping_path=inputs.offshore_mapping_netherlands
        )

        m = merge_network(n, nl)

    df_dsr = n_int.generators[n_int.generators.carrier == "dsr"]

    return m, df_dsr

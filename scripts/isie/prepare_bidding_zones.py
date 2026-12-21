# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
# SPDX-FileCopyrightText: Open Energy Transition gGmbH
#
# SPDX-License-Identifier: MIT
"""Prepare a solved PyPSA-NL network for bidding-zone level operational dispatch."""

import logging

import numpy as np
import pandas as pd
import pypsa

from scripts.cba.simplify_sb_network import (
    extend_primary_fuel_sources,
    make_links_unidirectional,
    move_bus_carrier_and_cleanup,
)

logger = logging.getLogger(__name__)


# TODO: check if functions are still valid due to bus name changes
def aggregate_buses(
    n: pypsa.Network,
    countries: list[str] = ["NL"],
    carriers: list[str] = ["AC", "low voltage", "H2"],
) -> None:
    """
    Merge all buses per country and carrier into one bus and reconnect components to it.

    AC buses become ``{country}00``, low voltage ``{country}00 low voltage`` and other carriers ``{country} {carrier}``.

    Parameters
    ----------
    n : pypsa.Network
        Network modified in place.
    countries : list[str], default ["NL"]
        Countries whose buses are aggregated.
    carriers : list[str], default ["AC", "low voltage", "H2"]
        Bus carriers to aggregate.

    Returns
    -------
    None
        Buses are replaced in place; numeric attributes are averaged, others take the mode.
    """

    # Create mapping to replace buses
    df = n.buses.loc[
        n.buses.country.isin(countries) & n.buses.carrier.isin(carriers),
        ["carrier", "country", "x", "y"],
    ].copy()

    carrier_map = {
        "AC": "",
        "low voltage": "RETE",
    }

    suffix = df.carrier.isin(carrier_map.keys())
    df["location"] = df.country + np.where(suffix, "00", "")
    df["new_name"] = df.location + (
        df.carrier.map(carrier_map).fillna(" " + df.carrier)
    )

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


def main(n: pypsa.Network, config: dict) -> None:
    """
    Convert a solved network into a fixed-capacity bidding-zone model for operational dispatch.

    Regional NL buses are aggregated only if ``config["build_netherlands"]["regionalize"]`` is true; then DC links are made unidirectional with hurdle costs, primary fuels extended, capacities fixed and low voltage merged into market nodes.

    Parameters
    ----------
    n : pypsa.Network
        Solved network modified in place.
    config : dict
        Workflow config providing ``build_netherlands.regionalize``, ``electricity.tyndp_conventional_carriers`` and ``cba.hurdle_costs``.

    Returns
    -------
    None
        The network is modified in place.
    """
    if config["build_netherlands"]["regionalize"]:
        aggregate_buses(n, countries=["NL"])

    # Make DC and DC_OH links uni-directional
    make_links_unidirectional(n, carrier=("DC", "DC_OH"))

    # Extend primary fuel sources capacity
    tyndp_conventional_carriers = config["electricity"]["tyndp_conventional_carriers"]
    extend_primary_fuel_sources(n, tyndp_conventional_carriers)

    # Fix optimal capacities from scenario building
    n.optimize.fix_optimal_capacities()

    hurdle_costs = config["cba"]["hurdle_costs"]

    n.links.loc[n.links.carrier == "DC", "marginal_cost"] = hurdle_costs
    logger.info(f"Applied hurdle costs of {hurdle_costs} EUR/MWh to DC links")

    # merge low voltage to market node
    move_bus_carrier_and_cleanup(n, from_carrier="low voltage")

    return

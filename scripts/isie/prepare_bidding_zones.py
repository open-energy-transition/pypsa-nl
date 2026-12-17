import logging

import numpy as np
import pandas as pd

from scripts.cba.simplify_sb_network import (
    extend_primary_fuel_sources,
    make_links_unidirectional,
    move_bus_carrier_and_cleanup,
)

logger = logging.getLogger(__name__)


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


def main(n, config):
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

    n.links.loc[n.links.carrier == "DC", "marginal_cost"] = hurdle_costs
    logger.info(f"Applied hurdle costs of {hurdle_costs} EUR/MWh to DC links")

    # merge low voltage to market node
    move_bus_carrier_and_cleanup(n, from_carrier="low voltage")

    return

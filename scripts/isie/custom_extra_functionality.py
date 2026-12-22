# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
# SPDX-FileCopyrightText: Open Energy Transition gGmbH
#
# SPDX-License-Identifier: MIT
"""Custom extra functionality constraints for the PyPSA-NL optimisation."""

import pandas as pd
import pypsa
from snakemake.script import Snakemake


def add_battery_duration_fix(n: pypsa.Network, snakemake: Snakemake) -> None:
    """
    Fix the energy/power ratio of extendable battery and home battery stores to their chargers.

    The ratio is ``tennet_adjustment.battery_system.{TSO,DSO}.max_load``, falling back to ``electricity.max_hours.battery``.

    Parameters
    ----------
    n : pypsa.Network
        Network with an already created linopy model (``n.model``).
    snakemake : snakemake.script.Snakemake
        Snakemake object providing access to the workflow ``config``.

    Returns
    -------
    None
        The network's optimisation model is modified in place.
    """

    for carrier in ["battery", "home battery"]:
        level = "DSO" if carrier == "home battery" else "TSO"

        energy_bool = n.stores.carrier.isin([carrier])
        energy_ext = n.stores[energy_bool].query("e_nom_extendable")

        charger_bool = n.links.carrier.isin([f"{carrier} charger"])
        chargers_ext = n.links[charger_bool].query("p_nom_extendable")

        max_hours = snakemake.config["tennet_adjustment"]["battery_system"][level].get(
            "max_load", snakemake.config["electricity"]["max_hours"]["battery"]
        )

        if not energy_ext.empty and not chargers_ext.empty:
            expr = (
                n.model["Store-e_nom"].loc[energy_ext.index]
                == n.model["Link-p_nom"].loc[chargers_ext.index] * max_hours
            )

            n.model.add_constraints(expr, name=f"NL-{carrier}-duration")


def distribute_TYNDP_carrier_limit(n: pypsa.Network, snakemake: Snakemake) -> None:
    """
    Constrain summed extendable capacity per carrier to the TYNDP target in ``{p,e}_nom_group``.

    Carriers not in ``extendable_carriers`` must match the target exactly; listed carriers must reach at least ``ext_factor[...]["min"]`` times the target.

    Parameters
    ----------
    n : pypsa.Network
        Network with an already created linopy model (``n.model``).
    snakemake : snakemake.script.Snakemake
        Snakemake object providing access to the workflow ``config``.

    Returns
    -------
    None
        The network's optimisation model is modified in place.
    """
    extendable_carriers = snakemake.config["extendable_carriers"]
    curtailable_carriers = snakemake.config["curtailable_carriers"]
    ext_factor = snakemake.config["ext_factor"]

    # When a carrier has a group value but is neither extendable nor curtailable.
    for name in n.component_attrs.keys():
        ext_carriers = extendable_carriers.get(name, [])
        curtail_carriers = curtailable_carriers.get(name, [])

        attr = "e" if name == "Store" else "p"
        c = n.components[name]

        if f"{attr}_nom_group" in c.static:
            mask_nom = (
                ~c.static[f"{attr}_nom_group"].isna()
                & ~c.static.carrier.isin(ext_carriers)
                & ~c.static.carrier.isin(curtail_carriers)
            )
            attr_nom = c.static[mask_nom].query(f"{attr}_nom_extendable")

            if not attr_nom.empty:
                expr_1 = (
                    n.model[f"{name}-{attr}_nom"]
                    .loc[attr_nom.index]
                    .groupby(attr_nom.carrier)
                    .sum()
                    == attr_nom.groupby("carrier")[f"{attr}_nom_group"].mean()
                )

                n.model.add_constraints(expr_1, name=f"{name}-dist-TYNDP")

    # When a carrier has a group value and are extendable.
    for name, carriers in extendable_carriers.items():
        min_ext_factor = ext_factor[name]["min"]

        attr = "e" if name == "Store" else "p"
        c = n.components[name]

        if f"{attr}_nom_group" in c.static:
            mask_min = ~c.static[f"{attr}_nom_group"].isna() & c.static.carrier.isin(
                carriers
            )
            attr_min = c.static[mask_min].query(f"{attr}_nom_extendable")

            if not attr_min.empty and min_ext_factor > 0.0:
                expr_2 = (
                    n.model[f"{name}-{attr}_nom"]
                    .loc[attr_min.index]
                    .groupby(attr_min.carrier)
                    .sum()
                    >= attr_min.groupby("carrier")[f"{attr}_nom_group"].mean()
                    * min_ext_factor
                )

                n.model.add_constraints(
                    expr_2, name=f"{name}-min{min_ext_factor}-TYNDP"
                )

    # When a carrier has a group value and are curtailable.
    for name, carriers in curtailable_carriers.items():
        attr = "e" if name == "Store" else "p"
        c = n.components[name]

        if f"{attr}_nom_group" in c.static:
            mask_max = ~c.static[f"{attr}_nom_group"].isna() & c.static.carrier.isin(
                carriers
            )
            attr_max = c.static[mask_max].query(f"{attr}_nom_extendable")

            if not attr_max.empty:
                expr_3 = (
                    n.model[f"{name}-{attr}_nom"]
                    .loc[attr_max.index]
                    .groupby(attr_max.carrier)
                    .sum()
                    <= attr_max.groupby("carrier")[f"{attr}_nom_group"].mean()
                )

                n.model.add_constraints(expr_3, name=f"{name}-max-TYNDP")


def custom_extra_functionality(
    n: pypsa.Network, snapshots: pd.Index, snakemake: Snakemake
) -> None:
    """
    Add the battery duration and TYNDP capacity distribution constraints to the model.

    Parameters
    ----------
    n : pypsa.Network
        Network with an already created linopy model (``n.model``).
    snapshots : pandas.Index
        Optimisation snapshots (unused).
    snakemake : snakemake.script.Snakemake
        Snakemake object providing access to the workflow ``config``.

    Returns
    -------
    None
        The network's optimisation model is modified in place.
    """

    add_battery_duration_fix(n, snakemake)

    distribute_TYNDP_carrier_limit(n, snakemake)

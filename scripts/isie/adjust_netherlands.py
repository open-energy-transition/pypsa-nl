# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
# SPDX-FileCopyrightText: Open Energy Transition gGmbH
#
# SPDX-License-Identifier: MIT

"""
Adjust the Netherlands model and prepare it for the iteration runs.

Reads ``snakemake.input.network``, optionally regionalises the Netherlands
(``params.regionalize``), integrates TenneT ETM data if
``params.tennet_adjustment["tennet_xlsx"]`` exists, makes the carriers in
``params.extendable_carriers`` extendable with ``params.ext_factor`` bounds and
writes the network to ``snakemake.output[0]``.
"""

import logging
import os

import pandas as pd
import pypsa

from scripts._helpers import (
    configure_logging,
    set_scenario_config,
)
from scripts.isie.integrate_tennet_etm import main as integrate_tennet_etm
from scripts.isie.regionalize_netherlands import main as regionalize_netherlands

logger = logging.getLogger(__name__)


def make_technologies_expandable(
    n: pypsa.Network,
    extendable_carriers: dict[str, list[str]],
    ext_factor: dict[str, dict[str, float]],
) -> pypsa.Network:
    """
    Enable capacity expansion for selected technologies and bound it relative to their existing nominal capacities.

    Parameters
    ----------
    n : pypsa.Network
        Network to modify.
    extendable_carriers : dict[str, list[str]]
        Mapping of component names to lists of expandable carrier names.
    ext_factor : dict[str, dict[str, float]]
        Mapping of component names to ``min`` and ``max`` factors applied to the
        nominal capacity to set ``*_nom_min`` and ``*_nom_max``.

    Returns
    -------
    pypsa.Network
        The modified network.
    """
    for name, carriers in extendable_carriers.items():
        attr = "e" if name == "Store" else "p"
        c = n.components[name]
        index = c.static.carrier.isin(carriers)
        c.static.loc[index, f"{attr}_nom_extendable"] = True

        if name in ext_factor.keys():
            attr_nom = c.static.loc[index, f"{attr}_nom"]
            c.static.loc[index, f"{attr}_nom_min"] = attr_nom * ext_factor[name]["min"]
            c.static.loc[index, f"{attr}_nom_max"] = attr_nom * ext_factor[name]["max"]

    return n


def make_technologies_curtailable(
    n: pypsa.Network,
    curtailable_carriers: dict[str, list[str]],
) -> pypsa.Network:
    """
    Enable capacity curtailable for selected technologies and bound it relative to their existing nominal capacities.

    Parameters
    ----------
    n : pypsa.Network
        Network to modify.
    curtailable_carriers : dict[str, list[str]]
        Mapping of component names to lists of expandable carrier names.
    ext_factor : dict[str, dict[str, float]]
        Mapping of component names to ``min`` and ``max`` factors applied to the
        nominal capacity to set ``*_nom_min`` and ``*_nom_max``.

    Returns
    -------
    pypsa.Network
        The modified network.
    """
    for name, carriers in curtailable_carriers.items():
        attr = "e" if name == "Store" else "p"
        c = n.components[name]

        index = c.static.carrier.isin(carriers)
        if f"{attr}_nom_group" in c.static:
            index &= c.static[f"{attr}_nom_group"].isna()
        c.static.loc[index, f"{attr}_nom_extendable"] = True

        attr_nom = c.static.loc[index, f"{attr}_nom"]
        c.static.loc[index, f"{attr}_nom_min"] = 0
        c.static.loc[index, f"{attr}_nom_max"] = attr_nom

    return n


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


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "adjust_netherlands", run="test-run", horizon="2050", iteration="0"
        )
    configure_logging(snakemake)
    set_scenario_config(snakemake)

    regionalize = snakemake.params.regionalize
    tennet_adjustment = snakemake.params.tennet_adjustment
    tennet_xlsx = tennet_adjustment["tennet_xlsx"]

    n = pypsa.Network(snakemake.input.network)

    if regionalize:
        n, df_dsr = regionalize_netherlands(n, snakemake.input)
    else:
        df_dsr = pd.DataFrame()

    if tennet_xlsx:
        if os.path.exists(tennet_xlsx):
            n = integrate_tennet_etm(
                n,
                tennet_xlsx,
                tennet_adjustment,
                regionalize,
                df_dsr,
                snakemake.wildcards,
            )
        else:
            raise FileNotFoundError(f"TenneT file missing: {tennet_xlsx}")
    else:
        logger.info("TenneT values not integrated")

    n = make_technologies_expandable(
        n,
        extendable_carriers=snakemake.params["extendable_carriers"],
        ext_factor=snakemake.params["ext_factor"],
    )

    n = group_extendable_carriers(
        n,
        extendable_carriers=snakemake.params["extendable_carriers"],
        countries=["NL"],
    )

    n = make_technologies_curtailable(
        n,
        curtailable_carriers=snakemake.params["curtailable_carriers"],
    )

    n.export_to_netcdf(snakemake.output[0])

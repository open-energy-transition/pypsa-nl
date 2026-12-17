# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

"""
Adjust the Netherlands model and prepare it for the iteration runs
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
    extendable_carriers: dict,
    ext_factor: dict,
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

        if name in ext_factor.keys():
            attr_nom = c.static.loc[c.static.carrier.isin(carriers), f"{attr}_nom"]
            c.static.loc[c.static.carrier.isin(carriers), f"{attr}_nom_min"] = (
                attr_nom * ext_factor[name]["min"]
            )
            c.static.loc[c.static.carrier.isin(carriers), f"{attr}_nom_max"] = (
                attr_nom * ext_factor[name]["max"]
            )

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

    if os.path.exists(tennet_xlsx):
        n = integrate_tennet_etm(
            n, tennet_xlsx, tennet_adjustment, regionalize, df_dsr, snakemake.wildcards
        )
    else:
        logger.warning(f"TenneT file missing: {tennet_xlsx}")

    n = make_technologies_expandable(
        n,
        extendable_carriers=snakemake.params["extendable_carriers"],
        ext_factor=snakemake.params["ext_factor"],
    )

    n.export_to_netcdf(snakemake.output[0])

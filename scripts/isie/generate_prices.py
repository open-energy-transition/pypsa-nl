# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
# SPDX-FileCopyrightText: Open Energy Transition gGmbH
#
# SPDX-License-Identifier: MIT
import logging

import pandas as pd
import re
import pypsa

from scripts._helpers import (
    configure_logging,
    set_scenario_config,
)

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "generate_prices",
            configfiles="config/config.tyndp-isie.yaml",
            clusters="all",
            opts="",
            sector_opts="",
            planning_horizons=2050,
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    n = pypsa.Network(snakemake.input[0])

    bus_carrier = "low voltage" if "low voltage" in n.buses.carrier.unique() else "AC"
    buses_i = n.buses[(n.buses.country == "NL") & (n.buses.carrier == bus_carrier)].index

    marginal_price = n.statistics.prices(groupby_time=False).T

    # Resample to 15-minute resolution (linear interpolation)
    marginal_price = marginal_price.resample("15min").interpolate(method="time")

    # convert index from weather year to 2050 using ISO 8601
    marginal_price.index = marginal_price.index.map(
        lambda dt: dt.replace(year=2050).isoformat()
    )

    for bus in buses_i:
        df = pd.DataFrame({"price_eur_per_mwh" : marginal_price[bus], "tou_tariff_eur_per_mwh": 0.0})
        df.index.name = "timestamp"

        number = int(re.search(r'\d+', bus).group())
        df.to_csv(snakemake.output[f"output_{number}"])
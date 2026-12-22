# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
# SPDX-FileCopyrightText: Open Energy Transition gGmbH
#
# SPDX-License-Identifier: MIT
"""Export NL nodal electricity prices as 15-minute CSV time series."""

import logging
import re

import pandas as pd
import pypsa

from scripts._helpers import (
    configure_logging,
    set_scenario_config,
)

logger = logging.getLogger(__name__)


def generate_prices(
    n: pypsa.Network,
    bus_carrier: str,
    country: str,
    output: str,
) -> None:
    """
    Write 15-minute marginal price time series for onshore buses of a given country and carrier.

    Prices are linearly interpolated in time and timestamps are shifted to year 2050 in ISO 8601 format.

    Parameters
    ----------
    n : pypsa.Network
        Network containing the marginal price data.
    bus_carrier : str
        Carrier type of the buses to select.
    country : str
        Country of the buses to select.
    output : str
        Key of the global ``snakemake.output`` used for the file names, suffixed with the bus number if several buses match.

    Returns
    -------
    None
        Price data is saved as one CSV file per bus.
    """
    buses = n.buses[
        (n.buses.country == country)
        & (n.buses.carrier == bus_carrier)
        & (n.buses.type == "")  # Remove offshore buses
    ].index

    marginal_prices = n.statistics.prices(groupby_time=False).T

    # Resample to 15-minute resolution (linear interpolation)
    marginal_prices = marginal_prices.resample("15min").interpolate(method="time")

    # convert index from weather year to 2050 using ISO 8601
    marginal_prices.index = marginal_prices.index.map(
        lambda dt: dt.replace(year=2050).isoformat()
    )

    for bus in buses:
        df = pd.DataFrame(
            {"price_eur_per_mwh": marginal_prices[bus], "tou_tariff_eur_per_mwh": 0.0}
        )
        df.index.name = "timestamp"

        if len(buses) == 1:
            filename = snakemake.output[output]
        else:
            number = int(re.search(r"\d+", bus).group())
            filename = snakemake.output[f"{output}_{number}"]

        df.to_csv(filename)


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

    n_solved = pypsa.Network(snakemake.input.solved[0])

    generate_prices(
        n_solved,
        bus_carrier="low voltage",
        country="NL",
        output="dyn",
    )

    n_operations = pypsa.Network(snakemake.input.operations[0])

    generate_prices(
        n_operations,
        bus_carrier="AC",
        country="NL",
        output="dam",
    )

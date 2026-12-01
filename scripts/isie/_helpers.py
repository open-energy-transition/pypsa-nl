# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
# SPDX-FileCopyrightText: Open Energy Transition gGmbH
#
# SPDX-License-Identifier: MIT
import numpy as np
import pandas as pd
import pypsa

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

        bus_without_carrier = (
            n.buses.index[n.buses.carrier == bus_carrier[bus_col]]
            .difference(df_carrier[bus_col])
        )

        df = pd.DataFrame({
            bus_col: bus_without_carrier,
            "p_nom": 0,
            "p_nom_min": 0,
            "p_nom_max": np.inf,
            "p_nom_group": np.nan,
        })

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

        m.add("Link",df.index, **df)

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
        c.static.loc[c.static.carrier.isin(carriers),f"{attr}_nom_extendable"] = True
        c.static.loc[c.static.carrier.isin(carriers),f"{attr}_nom_min"] *= min_ext_factor
    
    return n
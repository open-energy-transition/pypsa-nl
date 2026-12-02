# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
# SPDX-FileCopyrightText: Open Energy Transition gGmbH
#
# SPDX-License-Identifier: MIT


configfile: "config/ISIE/pypsa-nl.yaml"


# PyPSA-NL specific
rule build_tennet_busshapes:
    input:
        admin_shapes=resources("admin_shapes.geojson"),
        archetypen_buurten="data/ISIE/archetypen_buurten.geojson",
        pockets_traces="data/ISIE/pockets_traces.geojson",
    output:
        # pockets_archetypes=resources("pockets_archetypes_{clusters}_{base_network}.geojson"),
        busshape="data/busshapes/simplified_{clusters}_osm.geojson",
    message:
        "Building the busshape based on TenneT"
    # log:
    #     logs("build_tennet_busshapes_{clusters}_{base_network}.log"),
    script:
        scripts("isie/build_tennet_busshapes.py")


def align_configuration(w):
    import yaml

    config_temp = {
        "planning_horizons": [int(w.horizon)],
        "snapshots": config["snapshots"],
        "atlite": config["atlite"],
        "clustering": {"temporal": config["clustering"]["temporal"]},
    }

    with open("config.temp.yaml", "w") as file:
        yaml.safe_dump(config_temp, file, default_flow_style=False)

    return []


rule create_netherland_core:
    input:
        check=align_configuration,
        config="config/ISIE/config.nl-core.yaml",
    output:
        network=resources("networks/nl_{horizon}.nc"),
    params:
        resolution_sector=config_provider("clustering", "temporal", "resolution_sector"),
    message:
        "Build an unsolved, high-resolution, electricity-only model for the Netherlands"
    shell:
        """
        snakemake resources/nl-core/networks/composed_{wildcards.horizon}.nc --configfile config/ISIE/config.nl-core.yaml config.temp.yaml --rerun-incomplete -call --unlock
        snakemake resources/nl-core/networks/composed_{wildcards.horizon}.nc --configfile config/ISIE/config.nl-core.yaml config.temp.yaml --rerun-incomplete -call
        mv resources/nl-core/networks/composed_{wildcards.horizon}.nc {output}
        rm config.temp.yaml
        """


if config["isie_workflow"]["regionalize"]:

    rule final_adjustment_regionalize:
        input:
            network_nl=resources("networks/nl_{horizon}.nc"),
            network=resources("networks/composed_{horizon}.nc"),
            # tyndp_trajectories=resources("tyndp_trajectories.csv"),
        output:
            network=resources("networks/composed_{horizon}_adjusted.nc"),
        params:
            tennet_adjustment=config_provider("tennet_adjustment"),
            res_tyndp_mapping=config_provider("res_tyndp_mapping"),
            store_tyndp_mapping=config_provider("store_tyndp_mapping"),
        message:
            "Combine two networks and make final adjustment"
        script:
            scripts("isie/final_adjustment_regionalize.py")

else:

    rule final_adjustment:
        input:
            network=resources("networks/composed_{horizon}.nc"),
            tech_costs=resources("costs_{horizon}_processed.csv"),
            # tyndp_trajectories=resources("tyndp_trajectories.csv"),
        output:
            network=resources("networks/composed_{horizon}_adjusted.nc"),
        params:
            tennet_adjustment=config_provider("tennet_adjustment"),
        message:
            "Make final adjustment"
        script:
            scripts("isie/final_adjustment.py")


if config["isie_workflow"]["iterate"]:

    rule integrate_local_flex:
        input:
            network=resources("networks/composed_{horizon}_adjusted.nc"),
            isie_input=config["isie"]["input"],
        output:
            network=resources("networks/composed_{horizon}_adjusted_isie.nc"),
        script:
            scripts("isie/integrate_local_flex.py")


def define_prices_outputs():
    base_path = RESULTS + f"price_curves/{config["run"]["name"]}_"
    outputs = {"dam": f"{base_path}prices.csv"}

    if config["isie_workflow"]["regionalize"]:
        outputs.update({
            f"dyn_{r}": f"{base_path}region{r}_prices.csv"
            for r in range(1, 17)
        })
    else:
        outputs["dyn"] = f"{base_path}region_prices.csv"

    return outputs


rule generate_prices:
    input:
        solved=expand(
            RESULTS + "networks/solved_{horizon}.nc",
            run=config["run"]["name"],
            horizon=config["planning_horizons"][-1],
        ),
        operations=expand(
            RESULTS + "networks/operations_{horizon}.nc",
            run=config["run"]["name"],
            horizon=config["planning_horizons"][-1],
        ),
    output:
        **define_prices_outputs(), 
    script:
        scripts("isie/generate_prices.py")


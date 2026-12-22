# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
# SPDX-FileCopyrightText: Open Energy Transition gGmbH
#
# SPDX-License-Identifier: MIT

# configfile: "config/isie/pypsa-nl.yaml"


# PyPSA-NL specific
rule build_tennet_busshapes:
    input:
        admin_shapes=resources("admin_shapes.geojson"),
        archetypen_buurten="data/isie/archetypen_buurten.geojson",
        pockets_traces="data/isie/pockets_traces.geojson",
    output:
        busshape="data/busshapes/simplified_{clusters}_osm.geojson",
    message:
        "Building the busshape based on TenneT"
    script:
        scripts("isie/build_tennet_busshapes.py")


def align_configuration(w):
    import yaml

    config_temp = {
        "planning_horizons": [int(w.horizon)],
        "snapshots": config["snapshots"],
        "clustering": {"temporal": config["clustering"]["temporal"]},
    }

    with open("config.temp.yaml", "w") as file:
        yaml.safe_dump(config_temp, file, default_flow_style=False)

    return []


rule create_netherland_core:
    input:
        check=align_configuration,
        config="config/isie/config.nl-core.yaml",
    output:
        network=resources("networks/nl_{horizon}.nc"),
        onshore_regions=resources("nl_onshore_regions_{horizon}.geojson"),
    params:
        resolution_sector=config_provider("clustering", "temporal", "resolution_sector"),
    message:
        "Build an unsolved, high-resolution, electricity-only model for the Netherlands"
    shell:
        """
        snakemake resources/nl-core/networks/composed_{wildcards.horizon}.nc --configfile config/isie/config.nl-core.yaml config.temp.yaml --rerun-incomplete -call --unlock
        snakemake resources/nl-core/networks/composed_{wildcards.horizon}.nc --configfile config/isie/config.nl-core.yaml config.temp.yaml --rerun-incomplete -call
        mv resources/nl-core/networks/composed_{wildcards.horizon}.nc {output.network}
        mv resources/nl-core/onshore_regions.geojson {output.onshore_regions}
        rm config.temp.yaml
        """


def input_adjust_netherlands(w):

    if config["build_netherlands"]["regionalize"]:
        return {
            "network_nl": resources("networks/nl_{horizon}.nc"),
            "onshore_regions": resources("nl_onshore_regions_{horizon}.geojson"),
            "offshore_mapping_netherlands": "data/isie/offshore_mapping_netherlands.csv",
        }

    else:
        return {}


rule adjust_netherlands:
    input:
        unpack(input_adjust_netherlands),
        network=resources("networks/composed_{horizon}.nc"),
    output:
        network=resources("networks/composed_{horizon}_{iteration}.nc"),
    log:
        RESULTS + "logs/adjust_netherlands_{horizon}_{iteration}.log",
    params:
        regionalize=config_provider("build_netherlands", "regionalize"),
        tennet_adjustment=config_provider("tennet_adjustment"),
        extendable_carriers=config_provider("extendable_carriers"),
        curtailable_carriers=config_provider("curtailable_carriers"),
        ext_factor=config_provider("ext_factor"),
    message:
        "Make adjustment in the Netherland model"
    script:
        scripts("isie/adjust_netherlands.py")


rule solve_network_iterate:
    input:
        network=resources("networks/composed_{horizon}_{iteration}.nc"),
    output:
        network=RESULTS + "networks/solved_{horizon}_{iteration}.nc",
        model=(
            RESULTS + "models/solved_{horizon}_{iteration}.nc"
            if config["solving"]["options"]["store_model"]
            else []
        ),
    log:
        solver=normpath(RESULTS + "logs/solve_network/solver_{horizon}_{iteration}.log"),
        memory=RESULTS + "logs/solve_network/memory_{horizon}_{iteration}.log",
        python=RESULTS + "logs/solve_network/python_{horizon}_{iteration}.log",
    benchmark:
        (RESULTS + "benchmarks/performances/solve_network_{horizon}_{iteration}.log")
    shadow:
        shadow_config
    threads: solver_threads
    resources:
        mem_mb=config_provider("solving", "mem_mb"),
        runtime=config_provider("solving", "runtime", default="6h"),
    params:
        solving=config_provider("solving"),
        foresight=config_provider("foresight"),
        planning_horizons=config_provider("planning_horizons"),
        sector=config_provider("sector"),
        co2_sequestration_potential=config_provider(
            "sector", "co2_sequestration_potential"
        ),
        custom_extra_functionality=input_custom_extra_functionality,
    script:
        scripts("solve_network.py")


rule solve_operations_network_iterate:
    input:
        network=RESULTS + "networks/solved_{horizon}_{iteration}.nc",
    output:
        network=RESULTS + "networks/operations_{horizon}_{iteration}.nc",
    log:
        solver=normpath(
            RESULTS + "logs/solve_operations_network/solver_{horizon}_{iteration}.log"
        ),
        memory=RESULTS
        + "logs/solve_operations_network/memory_{horizon}_{iteration}.log",
        python=RESULTS
        + "logs/solve_operations_network/python_{horizon}_{iteration}.log",
    benchmark:
        (
            RESULTS
            + "benchmarks/performances/solve_operations_network_{horizon}_{iteration}.log"
        )
    shadow:
        shadow_config
    threads: solver_threads
    resources:
        mem_mb=config_provider("solving", "mem_mb"),
        runtime=config_provider("solving", "runtime", default="6h"),
    params:
        solving=config_provider("solving"),
        foresight=config_provider("foresight"),
        planning_horizons=config_provider("planning_horizons"),
        sector=config_provider("sector"),
        co2_sequestration_potential=config_provider(
            "sector", "co2_sequestration_potential"
        ),
        custom_extra_functionality=input_custom_extra_functionality,
    script:
        scripts("solve_operations_network.py")


def define_prices_outputs():
    base_path = RESULTS + f"price_curves/{config["run"]["name"]}_"
    outputs = {"dam": f"{base_path}prices.csv"}

    if config["build_netherlands"]["regionalize"]:
        outputs.update(
            {f"dyn_{r}": f"{base_path}region{r}_prices.csv" for r in range(1, 17)}
        )
    else:
        outputs["dyn"] = f"{base_path}region_prices.csv"

    return outputs


rule generate_prices:
    input:
        solved=expand(
            RESULTS + "networks/solved_{horizon}_{iteration}.nc",
            run=config["run"]["name"],
            horizon=config["planning_horizons"][-1],
            iteration=[0],
        ),
        operations=expand(
            RESULTS + "networks/operations_{horizon}_{iteration}.nc",
            run=config["run"]["name"],
            horizon=config["planning_horizons"][-1],
            iteration=[0],
        ),
    output:
        **define_prices_outputs(),
    script:
        scripts("isie/generate_prices.py")

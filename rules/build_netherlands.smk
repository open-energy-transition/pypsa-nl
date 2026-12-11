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
    params:
        resolution_sector=config_provider("clustering", "temporal", "resolution_sector"),
    message:
        "Build an unsolved, high-resolution, electricity-only model for the Netherlands"
    shell:
        """
        snakemake resources/nl-core/networks/composed_{wildcards.horizon}.nc --configfile config/isie/config.nl-core.yaml config.temp.yaml --rerun-incomplete -call --unlock
        snakemake resources/nl-core/networks/composed_{wildcards.horizon}.nc --configfile config/isie/config.nl-core.yaml config.temp.yaml --rerun-incomplete -call
        mv resources/nl-core/networks/composed_{wildcards.horizon}.nc {output}
        rm config.temp.yaml
        """
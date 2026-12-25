# Единая точка входа: snakemake --cores 1

rule all:
    input:
        "reports/metrics.json",


rule prepare:
    input:
        raw="data/raw/adults.csv",
        params="params.yaml",
    output:
        train="data/processed/train.csv",
        test="data/processed/test.csv",
    shell:
        "adult-income prepare {input.raw} {output.train} {output.test} --params {input.params}"


rule train:
    input:
        train="data/processed/train.csv",
        params="params.yaml",
    output:
        model="models/model.joblib",
    shell:
        "adult-income train {input.train} {output.model} --params {input.params}"


rule evaluate:
    input:
        model="models/model.joblib",
        test="data/processed/test.csv",
    output:
        metrics="reports/metrics.json",
    shell:
        "adult-income evaluate {input.model} {input.test} {output.metrics}"

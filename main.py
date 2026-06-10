from automl import AutoML

pipeline = AutoML(
    file_path="data\covid_toy - covid_toy.csv",
    target="has_covid"   # or your real column name
)

pipeline.run()
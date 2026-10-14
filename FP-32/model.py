


# for sst2 data
from data.load_data import load_sst2

dataset = load_sst2()

train_data = dataset["train"]
val_data = dataset["validation"]
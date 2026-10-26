from data.load_sst2 import load_sst2

dataset = load_sst2()

train_data = dataset["train"]
val_data = dataset["validation"]
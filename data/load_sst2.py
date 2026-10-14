from datasets import load_dataset

def load_sst2():
    dataset = load_dataset("nyu-mll/glue", "sst2")
    return dataset


if __name__ == "__main__":
    dataset = load_sst2()

    print(dataset)
    print(dataset["train"][0])
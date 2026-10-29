"""Compatibility entry point; shared loading lives in data.preprocessing."""

if __package__:
    from .preprocessing import load_sst2
else:
    # Preserve ``python3 data/load_sst2.py`` as well as package imports.
    from preprocessing import load_sst2


if __name__ == "__main__":
    dataset = load_sst2()

    print(dataset)
    print(dataset["train"][0])

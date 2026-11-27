"""Which Copernicus-Bench flood_s1 chips go into training, validation and test
for the event-held-out task (no torchgeo needed, so the smoke test checks it).

ood_split.json (June 2026) maps each Kuro Siwo flood event to its chips as
(official split, index) pairs, and names 15 training and 5 held-out events.
The June runs trained on every chip of the training events and chose their
epoch on the held-out events themselves. From 2026-10-11 the chips of the
training events that Copernicus-Bench puts in its own val split are kept out
of training and used to choose the epoch; the held-out events are only scored.
"""


def event_items(region_index, events, splits):
    """(official split, index) of every chip of the given events whose official
    split is in `splits`, events in the order given, chips in file order."""
    return [tuple(x) for e in events for x in region_index[e] if x[0] in splits]


def event_split(split_file):
    """{"train", "val", "test"} -> chip list, from a loaded ood_split.json."""
    ri = split_file["region_index"]
    return {"train": event_items(ri, split_file["train_regions"], ("train", "test")),
            "val": event_items(ri, split_file["train_regions"], ("val",)),
            "test": event_items(ri, split_file["test_regions"], ("train", "val", "test"))}

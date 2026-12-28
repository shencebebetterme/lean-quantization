"""Only the public pre-transfer decision may be used on the reserved utterances."""
from plan import HERE, digest, read, require
from cert import check_graphs, validate

DECISION = "98d83a9c3e4b996a6a2c00871ec8409c0875831c"
LOCK = {
    "plan.json": "629b5ca52f72dfccba9a9d588c5282bd652866abaf8e13586911aa5fe80b8162",
    "decision/graphs.json": "4b4c9d10aeb654e154d0761a0716759d9f29f42804c7c2e192f4a2e24e9d2a01",
    "decision/search.json": "024c319dbfe2b0836a7a2b81f72140a39cfbebb05c3c9585a055753465f33ab7",
    "decision/verified.json": "2304ad1aafed343392664911ee97db37a0ee887e81090a4a47228a2b2928461b",
}


def frozen():
    for file, fingerprint in LOCK.items():
        require(digest(HERE / file) == fingerprint, "transfer protocol changed")
    traces = read(HERE / "decision/search.json")
    graphs = read(HERE / "decision/graphs.json")
    validate(traces)
    check_graphs(traces["summary"], graphs)
    return graphs

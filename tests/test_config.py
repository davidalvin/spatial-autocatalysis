import numpy as np

from jvnlab import config
from jvnlab.viewer.app import RANDOM_INJECT


def _write(tmp_path, text):
    p = tmp_path / "w.yaml"
    p.write_text(text)
    return str(p)


def test_template_roundtrips(tmp_path):
    p = str(tmp_path / "t.yaml")
    config.write_template(p)
    kw = config.load(p)  # must parse without error
    assert kw["random_spec"]["shape"] == (120, 200)
    assert kw["inject_edge"] == "left"
    assert kw["inject_state"] == RANDOM_INJECT
    assert kw["inject_pool"] == [9, 10, 11, 12, 13, 14, 15, 16]


def test_random_null_probability(tmp_path):
    p = _write(tmp_path, """
world: {width: 50, height: 40}
init: {mode: random, null_probability: 0.8, seed: 5}
injection: {enabled: false}
""")
    kw = config.load(p)
    rs = kw["random_spec"]
    assert rs["shape"] == (40, 50) and rs["seed"] == 5
    assert abs(rs["weights"][0] - 0.8) < 1e-9
    assert "inject_edge" not in kw  # injection disabled


def test_selfrep_mode(tmp_path):
    p = _write(tmp_path, "init: {mode: selfrep}\n")
    kw = config.load(p)
    assert kw["random_spec"] is None
    assert kw["pattern_path"].endswith(".rle")


def test_single_state_injector_is_fixed(tmp_path):
    p = _write(tmp_path, """
init: {mode: random}
injection: {enabled: true, edge: top, states: {21: true}}
""")
    kw = config.load(p)
    assert kw["inject_state"] == 21
    assert kw["inject_pool"] is None


def test_weighted_injection(tmp_path):
    p = _write(tmp_path, """
init: {mode: random}
injection: {enabled: true, edge: left, states: {9: 3, 13: 1}}
""")
    kw = config.load(p)
    assert kw["inject_state"] == RANDOM_INJECT
    assert kw["inject_pool"] == [9, 13]
    assert kw["inject_weights"] == [3.0, 1.0]


def test_mutation(tmp_path):
    p = _write(tmp_path, """
init: {mode: random}
injection: {enabled: false}
mutation: {rate: 0.001, states: [0, 9, 10, 11, 12]}
""")
    kw = config.load(p)
    assert kw["mutation_rate"] == 0.001
    assert kw["mutation_pool"] == [0, 9, 10, 11, 12]
    assert kw["mutation_weights"] is None  # equal weights collapse to uniform


def test_mutation_state_map(tmp_path):
    p = _write(tmp_path, """
init: {mode: random}
injection: {enabled: false}
mutation:
  rate: 0.001
  states:
    25: false
    26: true
    27: false
""")
    kw = config.load(p)
    assert kw["mutation_pool"] == [26]
    assert kw["mutation_weights"] is None


def test_weighted_mutation(tmp_path):
    p = _write(tmp_path, """
init: {mode: random}
injection: {enabled: false}
mutation: {rate: 0.001, states: {0: 3, 26: 1}}
""")
    kw = config.load(p)
    assert kw["mutation_pool"] == [0, 26]
    assert kw["mutation_weights"] == [3.0, 1.0]


def test_mutation_absent_by_default(tmp_path):
    p = _write(tmp_path, "init: {mode: random}\n")
    assert "mutation_rate" not in config.load(p)


def test_excitation(tmp_path):
    p = _write(tmp_path, """
init: {mode: random}
injection: {enabled: false}
excitation:
  rate: 0.0001
  states: {9: true, 25: true, 27: 2}
""")
    kw = config.load(p)
    assert kw["excite_rate"] == 0.0001
    assert kw["excite_pool"] == [9, 25, 27]
    assert kw["excite_weights"] == [1.0, 1.0, 2.0]


def test_excitation_default_pool(tmp_path):
    p = _write(tmp_path, """
init: {mode: random}
injection: {enabled: false}
excitation: {rate: 0.001}
""")
    kw = config.load(p)
    assert kw["excite_pool"] is None and kw["excite_weights"] is None


def test_excitation_rejects_unexcitable_states(tmp_path):
    import pytest

    p = _write(tmp_path, """
init: {mode: random}
injection: {enabled: false}
excitation: {rate: 0.001, states: {13: true}}
""")
    with pytest.raises(ValueError, match="not excitable"):
        config.load(p)


def test_excitation_absent_by_default(tmp_path):
    p = _write(tmp_path, "init: {mode: random}\n")
    assert "excite_rate" not in config.load(p)


def test_explicit_init_weights(tmp_path):
    p = _write(tmp_path, """
init: {mode: random, weights: {0: 5, 9: 1, 25: 1}}
injection: {enabled: false}
""")
    w = np.array(config.load(p)["random_spec"]["weights"])
    assert w[0] == 5 and w[9] == 1 and w[25] == 1 and w[1] == 0

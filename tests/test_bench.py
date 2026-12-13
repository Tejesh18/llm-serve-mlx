from bench.bench import pct


def test_percentiles():
    xs = [float(i) for i in range(1, 101)]
    assert pct(xs, 50) == 51.0 and pct(xs, 99) == 99.0 and pct([3.0], 99) == 3.0

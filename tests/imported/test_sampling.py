from collections import Counter

from trustbench.tasks.imported.sampling import allocate, select, stratified_sample


def rows(spec: dict[str, int]):
    return [(s, f"{s}-{i}") for s, n in spec.items() for i in range(n)]


def test_same_seed_same_rows_regardless_of_input_order():
    data = rows({"a": 50, "b": 30, "c": 5})
    one = stratified_sample(data, 20, "seed", key=lambda r: r[0], ident=lambda r: r[1])
    two = stratified_sample(list(reversed(data)), 20, "seed", key=lambda r: r[0], ident=lambda r: r[1])
    assert one == two
    assert len(one) == 20
    assert stratified_sample(data, 20, "other", key=lambda r: r[0], ident=lambda r: r[1]) != one


def test_every_stratum_gets_a_seat_and_the_rest_is_proportional():
    seats = allocate({"a": 50, "b": 30, "c": 5, "d": 1}, 20, "s")
    assert sum(seats.values()) == 20
    assert all(v >= 1 for v in seats.values())
    assert seats["a"] > seats["b"] > seats["c"]
    assert seats["d"] == 1


def test_fewer_seats_than_strata_and_more_seats_than_rows():
    assert sum(allocate({k: 3 for k in "abcdef"}, 4, "s").values()) == 4
    seats = allocate({"a": 2, "b": 1}, 10, "s")
    assert seats == {"a": 2, "b": 1}


def test_adding_a_row_upstream_moves_at_most_that_row():
    data = rows({"a": 40})
    before = stratified_sample(data, 10, "s", key=lambda r: r[0], ident=lambda r: r[1])
    after = stratified_sample(data + [("a", "a-new")], 10, "s", key=lambda r: r[0], ident=lambda r: r[1])
    assert len(set(before) - set(after)) <= 1


def test_strata_counts():
    data = rows({"a": 10, "b": 10})
    picked = stratified_sample(data, 6, "s", key=lambda r: r[0], ident=lambda r: r[1])
    assert Counter(r[0] for r in picked) == {"a": 3, "b": 3}


def test_select_keeps_order_and_fails_on_missing():
    data = rows({"a": 3})
    assert [r[1] for r in select(data, ["a-2", "a-0"], ident=lambda r: r[1])] == ["a-2", "a-0"]
    try:
        select(data, ["nope"], ident=lambda r: r[1])
    except KeyError:
        pass
    else:
        raise AssertionError("missing id accepted")

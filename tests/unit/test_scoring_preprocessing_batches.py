import numpy as np

from test_ensemble_output_buffers import ensemble


def test_standardisation_buffers_are_bounded_by_the_requested_batch(monkeypatch):
    model = ensemble()
    x, s = np.zeros((9, 3, 7)), np.zeros((9, 2))
    x[:, 0, 0], s[:, 0] = np.arange(9) / 20, np.arange(9) / 30
    x[1, 1, 2], s[3, 0] = np.nan, np.nan
    x[4, 0, 0], s[5, 1] = np.inf, -np.inf
    transform = model.standardiser.transform_for_scoring
    xn, sn = transform(x.astype(np.float32), s.astype(np.float32))
    calls = []

    def record(xb, sb):
        calls.append((len(xb), xb.dtype, sb.dtype))
        return transform(xb, sb)

    monkeypatch.setattr(model.standardiser, "transform_for_scoring", record)
    result = model.predict(x, s, batch_size=4)
    assert [n for n, _, _ in calls] == [4, 4, 1]
    assert all(xdtype == sdtype == np.float32 for _, xdtype, sdtype in calls)
    expected_cif = np.mean([xn[:, 0, 0] + i * .01 for i in range(8)], axis=0)
    expected_event = np.mean([sn[:, 0] + i * .01 for i in range(8)], axis=0)
    for k in range(6):
        np.testing.assert_array_equal(result["cif"][:, k, -1], expected_cif)
    for k in range(3):
        np.testing.assert_array_equal(result["event_prob"][:, k], expected_event)

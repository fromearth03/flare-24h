import numpy as np
import pandas as pd
import pytest

import flare


def flares(rows):
    return flare.clean_flares(pd.DataFrame(rows, columns=["ar_noaanum", "fl_goescls", "event_starttime", "event_peaktime"]))


def test_flare_class():
    assert flare.flare_class("M2.5") == pytest.approx(2.5e-5)
    assert np.isnan(flare.flare_class("nan"))


def test_old_satellites_are_put_on_the_new_scale():
    table = flares([[11944, "C7.0", "2014-01-01T06:45:00", "2014-01-01T06:49:00"], [13664, "C7.0", "2024-05-10T06:45:00", "2024-05-10T06:49:00"]])
    assert table.flux.tolist() == pytest.approx([1e-5, 7e-6])


def test_label_separates_past_and_future():
    table = flares([[11944, "M2.0", "2014-01-01T03:00:00", "2014-01-01T03:10:00"], [11944, "M5.0", "2014-01-02T00:00:00", "2014-01-02T00:10:00"],
                    [11999, "X1.0", "2014-01-01T12:00:00", "2014-01-01T12:10:00"]])
    sharps = pd.DataFrame({"time": pd.to_datetime(["2014-01-01 06:00", "2014-01-02 06:00"]), "regions": [[11944], [11944]], "HARPNUM": [1, 1]})
    out, _ = flare.label(sharps, table)
    assert out.flare.tolist() == [True, False]
    assert out.m_flares_24h.tolist() == [1, 1] and out.m_flares_before.tolist() == [1, 2]


def test_skill_of_a_constant_answer_is_zero():
    truth = np.array([1, 0, 0, 1], bool)
    assert flare.skill(truth, np.ones(4, bool))["tss"] == 0 and flare.skill(truth, truth)["tss"] == 1

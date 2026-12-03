"""TuneGains passes pidtuna's own tune notes into its report labelled as the TUNER's view of the PD it would output.

WHY (CAN 11 dress rehearsal, 2026-12-02): on a keep the skill leaves the board as found, integral included, but pidtuna's note said
the as-found kp and kd "come back with the integrator off (ilimit 0)": true of pidtuna's rejected PD fallback, false of the board,
which read back ilimit 1.0. A report must never describe a rejected candidate as the controller left on the board.
"""

from __future__ import annotations

from robot_skills.skills.tune_gains.bench import tuner_notes

PIDTUNA_FALLBACK_NOTE = ("The as-found gains integrate; a tune outputs PD only, so the as-found kp and kd come back with the integrator off "
                         "(ilimit 0) and 'after' is that controller's own held-out run.")


def test_on_a_keep_every_tuner_note_says_it_is_about_the_rejected_pd_candidate():
    labelled = tuner_notes([PIDTUNA_FALLBACK_NOTE, "another tuner note"], kept=True)
    assert len(labelled) == 2
    for note in labelled:
        assert note.startswith("tuner, about its PD candidate (rejected; the board was kept as found, integral included, "
                               "nothing written): "), note
    assert labelled[0].endswith(PIDTUNA_FALLBACK_NOTE), "the tuner's own words are kept, only labelled"


def test_on_a_write_the_notes_are_the_tuners_about_what_was_written():
    labelled = tuner_notes(["picked wn 40 rad/s"], kept=False)
    assert labelled == ["tuner: picked wn 40 rad/s"]


def test_no_notes_stay_no_notes():
    assert tuner_notes([], kept=True) == []

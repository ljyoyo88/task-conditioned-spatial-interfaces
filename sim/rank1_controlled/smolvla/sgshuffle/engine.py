"""Run the archived batch96 update, adding donor provenance to every log row."""
from ..sg_positive.engine import update as paired_update
from ..sg_positive.engine import optimizer_for, encoder_snapshot, encoder_change


def update(runtime, data, optimizer, generator, step, *, audit=False):
    data.set_update(step)
    row = paired_update(runtime, data, optimizer, generator, step, audit=audit)
    row['donor_ids_by_episode'] = data.last_donor_ids
    row['donor_schedule_update_index'] = step
    return row


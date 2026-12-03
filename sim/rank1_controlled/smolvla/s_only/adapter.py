"""Oracle binding stays here. The actor receives only the three declared arrays."""
import numpy as np
from ...interfaces.slots import OBJECTS, extract


class GeometryAdapter:
    def __init__(self, snapshot, target):
        self.snapshot, self.target = snapshot, target

    def from_record(self, poses, proprio, order=OBJECTS):
        return extract(self.snapshot, poses, proprio, self.target, order)

    def from_runtime(self, runtime):
        from ...scene.runtime import raw_proprio
        sim, domain = runtime.env.sim, runtime.domain
        # Current body transforms only. No scorer frame, contact, qvel, phase or history.
        poses = np.stack([np.r_[sim.data.body_xpos[domain.obj_body_id[n]],
                                    sim.data.body_xmat[domain.obj_body_id[n]]] for n in OBJECTS])
        return self.from_record(poses, raw_proprio(runtime))

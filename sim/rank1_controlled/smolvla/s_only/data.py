"""Same 475 anchors, labels and sampler; remove only normalized surrounding G."""
from ..sg_positive.data import TrainingData as SGTrainingData
from .conditioning import ablate_slots


class TrainingData(SGTrainingData):
    def __init__(self, bundle, device):
        super().__init__(bundle, device)
        self.values['slots'] = ablate_slots(self.values['slots'])

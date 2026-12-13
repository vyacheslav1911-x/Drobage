"""Pure state model for a future ROS trash-search coordinator.

This module does not publish ROS messages or command hardware. The caller must
establish navigation cancellation and a stationary base before capture, and
must enforce exclusive command ownership at the robot's actual command mux.
"""
from dataclasses import dataclass
from enum import Enum, auto


class State(Enum):
    EXPLORING = auto()
    STOPPING_FOR_SCAN = auto()
    DETECTING = auto()
    TRACKING = auto()
    STOPPING_FOR_VERIFY = auto()
    VERIFYING = auto()
    PICK_READY = auto()
    PICKING = auto()
    RECOVERY = auto()


@dataclass
class TrashCycle:
    state: State = State.EXPLORING
    generation: int = 0
    target_id: int = 0

    def begin_scan(self):
        if self.state is not State.EXPLORING:
            raise ValueError("scan can begin only during exploration")
        # Each scan has a new generation so late responses can be ignored.
        self.generation += 1
        self.state = State.STOPPING_FOR_SCAN

    def base_stopped(self):
        if self.state is State.STOPPING_FOR_SCAN:
            self.state = State.DETECTING
        elif self.state is State.STOPPING_FOR_VERIFY:
            self.state = State.VERIFYING
        elif self.state is State.RECOVERY:
            self.state = State.DETECTING
        else:
            raise ValueError("not waiting for the base to stop")
        return self.generation

    def detected(self, generation, valid):
        if generation != self.generation or self.state is not State.DETECTING:
            return False
        if valid:
            self.target_id += 1
            self.state = State.TRACKING
        else:
            self.state = State.RECOVERY
        return True

    def tracking_lost(self):
        if self.state is State.TRACKING:
            self.generation += 1
            self.state = State.RECOVERY

    def approach_complete(self):
        if self.state is not State.TRACKING:
            raise ValueError("approach completed without valid tracking")
        self.generation += 1
        self.state = State.STOPPING_FOR_VERIFY

    def verified(self, generation, same_target):
        if generation != self.generation or self.state is not State.VERIFYING:
            return False
        # A stopped robot is not sufficient for pickup: the target must also
        # be re-verified. A future ROS integration must enforce this interlock.
        self.state = State.PICK_READY if same_target else State.RECOVERY
        return True

    def arm_started(self):
        if self.state is not State.PICK_READY:
            raise ValueError("cannot pick before verification")
        self.state = State.PICKING

    def arm_finished(self):
        if self.state is not State.PICKING:
            raise ValueError("arm was not picking")
        self.state = State.EXPLORING

    @property
    def approach_allowed(self):
        return self.state is State.TRACKING

    @property
    def pick_allowed(self):
        return self.state is State.PICK_READY

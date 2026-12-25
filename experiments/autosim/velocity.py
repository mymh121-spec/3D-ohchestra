"""AutoSim predict entry point. Only the training examples determine the damping."""
import numpy as np

_gain = 1.0


def _step(inputs, axis):
    elapsed = np.maximum(inputs["elapsed_ms"], 1e-6)
    return (inputs["hand_" + axis] - inputs["prev_" + axis]) * inputs["horizon_ms"] / elapsed


def fit(train):
    global _gain
    x, y = train["inputs"], train["targets"]
    displacement = np.concatenate([_step(x, axis) for axis in "xyz"])
    actual = np.concatenate([y["next_" + axis] - x["hand_" + axis] for axis in "xyz"])
    norm = np.sum(displacement ** 2)
    _gain = float(np.clip(np.sum(displacement * actual) / norm, 0, 1.5)) if norm else 0.0


def predict(inputs):
    return {"next_" + axis: np.clip(inputs["hand_" + axis] + _gain * _step(inputs, axis),
                                    0 if axis == "z" else -1, 1) for axis in "xyz"}

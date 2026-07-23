import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_ur5e_example() -> dict:
    return {
        "base_rgb": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "wrist_rgb": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "eef_pos": np.random.rand(3).astype(np.float32),
        "eef_rot": np.random.rand(3).astype(np.float32),
        "gripper": np.random.rand(1).astype(np.float32),
        "prompt": "pick up the object",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class UR5eInputs(transforms.DataTransformFn):
    """Maps UR5e observation dict to Pi0/Pi0.5 model input format.

    State: [eef_pos(3), eef_rot_axis_angle(3), gripper(1)] = 7D
    Must match action space for DeltaActions to compute meaningful deltas.
    """

    model_type: _model.ModelType = _model.ModelType.PI05

    def __call__(self, data: dict) -> dict:
        # eef_pos = np.asarray(data["eef_pos"], dtype=np.float32)
        # eef_rot = np.asarray(data["eef_rot"], dtype=np.float32)
        # gripper = np.asarray(data["gripper"], dtype=np.float32)
        # if gripper.ndim == 0:
        #     gripper = gripper[np.newaxis]

        # state = np.concatenate([eef_pos, eef_rot, gripper])
        if "state" in data and "eef_pos" not in data:
            state = np.asarray(data["state"], dtype=np.float32)
            eef_pos = state[..., :3]
            eef_rot = state[..., 3:6]
            gripper = state[..., 6:7]
        else:
            eef_pos = np.asarray(data["eef_pos"], dtype=np.float32)
            eef_rot = np.asarray(data["eef_rot"], dtype=np.float32)
            gripper = np.asarray(data["gripper"], dtype=np.float32)
            if gripper.ndim == 0:
                gripper = gripper[np.newaxis]
            state = np.concatenate([eef_pos, eef_rot, gripper])

        base_image = _parse_image(data["base_rgb"])
        wrist_image = _parse_image(data["wrist_rgb"])

        match self.model_type:
            case _model.ModelType.PI0 | _model.ModelType.PI05:
                names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
                images = (base_image, wrist_image, np.zeros_like(base_image))
                image_masks = (np.True_, np.True_, np.False_)
            case _model.ModelType.PI0_FAST:
                names = ("base_0_rgb", "base_1_rgb", "wrist_0_rgb")
                images = (base_image, np.zeros_like(base_image), wrist_image)
                image_masks = (np.True_, np.True_, np.True_)
            case _:
                raise ValueError(f"Unsupported model type: {self.model_type}")

        inputs = {
            "state": state,
            "image": dict(zip(names, images, strict=True)),
            "image_mask": dict(zip(names, image_masks, strict=True)),
        }

        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])

        if "prompt" in data:
            if isinstance(data["prompt"], bytes):
                data["prompt"] = data["prompt"].decode("utf-8")
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class UR5eOutputs(transforms.DataTransformFn):
    """Extracts UR5e actions from model output (first 7 of padded 32D)."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :7])}

# # import numpy as np
# # import torch
# # import dill
# # import os, sys

# # current_file_path = os.path.abspath(__file__)
# # parent_directory = os.path.dirname(current_file_path)
# # sys.path.append(parent_directory)

# # from pi_model import *


# # # Encode observation for the model
# # def encode_obs(observation):
# #     input_rgb_arr = [
# #         observation["observation"]["head_camera"]["rgb"],
# #         observation["observation"]["right_camera"]["rgb"],
# #         observation["observation"]["left_camera"]["rgb"],
# #     ]
# #     input_state = observation["joint_action"]["vector"]

# #     return input_rgb_arr, input_state


# # def get_model(usr_args):
# #     train_config_name, model_name, checkpoint_id, pi0_step = (usr_args["train_config_name"], usr_args["model_name"],
# #                                                               usr_args["checkpoint_id"], usr_args["pi0_step"])
# #     return PI0(train_config_name, model_name, checkpoint_id, pi0_step)


# # def eval(TASK_ENV, model, observation):

# #     if model.observation_window is None:
# #         instruction = TASK_ENV.get_instruction()
# #         model.set_language(instruction)

# #     input_rgb_arr, input_state = encode_obs(observation)
# #     model.update_observation_window(input_rgb_arr, input_state)

# #     # ======== Get Action ========

# #     actions = model.get_action()[:model.pi0_step]

# #     for action in actions:
# #         TASK_ENV.take_action(action, action_type="qpos_direct")
# #         observation = TASK_ENV.get_obs()
# #         input_rgb_arr, input_state = encode_obs(observation)
# #         model.update_observation_window(input_rgb_arr, input_state)

# #     # ============================


# # def reset_model(model):
# #     model.reset_obsrvationwindows()



# import numpy as np
# import torch
# import os, sys

# current_file_path = os.path.abspath(__file__)
# parent_directory = os.path.dirname(current_file_path)
# sys.path.append(parent_directory)

# from pi_model import *


# # Encode observation for the model
# def encode_obs(observation):
#     input_rgb_arr = [
#         observation["observation"]["head_camera"]["rgb"],
#         observation["observation"]["right_camera"]["rgb"],
#         observation["observation"]["left_camera"]["rgb"],
#     ]
#     input_state = observation["joint_action"]["vector"]

#     return input_rgb_arr, input_state


# def get_model(usr_args):
#     train_config_name, model_name, checkpoint_id, pi0_step = (usr_args["train_config_name"], usr_args["model_name"],
#                                                               usr_args["checkpoint_id"], usr_args["pi0_step"])
#     return PI0(train_config_name, model_name, checkpoint_id, pi0_step)

# def _save_live_frame(model, observation):
#     if not getattr(model, "live_frame_dir", None):
#         return

#     camera_name = getattr(model, "live_frame_camera", "head_camera")
#     camera_obs = observation.get("observation", {}).get(camera_name)
#     if not camera_obs or "rgb" not in camera_obs:
#         return

#     live_dir = Path(model.live_frame_dir).expanduser()
#     live_dir.mkdir(parents=True, exist_ok=True)

#     image = Image.fromarray(camera_obs["rgb"].astype(np.uint8)).convert("RGB")
#     latest_path = live_dir / getattr(model, "live_frame_name", "latest.jpg")
#     tmp_path = live_dir / f".{latest_path.name}.tmp.jpg"
#     image.save(tmp_path, format="JPEG", quality=90)
#     tmp_path.replace(latest_path)


# def eval(TASK_ENV, model, observation):

#     if model.observation_window is None:
#         instruction = TASK_ENV.get_instruction()
#         model.set_language(instruction)

#     input_rgb_arr, input_state = encode_obs(observation)
#     model.update_observation_window(input_rgb_arr, input_state)

#     # ======== Get Action ========

#     actions = model.get_action()[:model.pi0_step]

#     for action in actions:
#         TASK_ENV.take_action(action, action_type="qpos_direct")
#         observation = TASK_ENV.get_obs()
#         input_rgb_arr, input_state = encode_obs(observation)
#         model.update_observation_window(input_rgb_arr, input_state)

#     # ============================


# def reset_model(model):
#     model.reset_obsrvationwindows()




import numpy as np
import torch
import os, sys
from pathlib import Path

from PIL import Image

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)
sys.path.append(parent_directory)

from pi_model import *


# Encode observation for the model
def encode_obs(observation):
    input_rgb_arr = [
        observation["observation"]["head_camera"]["rgb"],
        observation["observation"]["right_camera"]["rgb"],
        observation["observation"]["left_camera"]["rgb"],
    ]
    input_state = observation["joint_action"]["vector"]

    return input_rgb_arr, input_state


def get_model(usr_args):
    train_config_name, model_name, checkpoint_id, pi0_step = (usr_args["train_config_name"], usr_args["model_name"],
                                                              usr_args["checkpoint_id"], usr_args["pi0_step"])
    model = PI0(train_config_name, model_name, checkpoint_id, pi0_step)
    model.live_frame_dir = usr_args.get("live_frame_dir")
    model.live_frame_camera = usr_args.get("live_frame_camera", "head_camera")
    model.live_frame_name = usr_args.get("live_frame_name", "latest.jpg")
    return model


def _save_live_frame(model, observation):
    if not getattr(model, "live_frame_dir", None):
        return

    camera_name = getattr(model, "live_frame_camera", "head_camera")
    camera_obs = observation.get("observation", {}).get(camera_name)
    if not camera_obs or "rgb" not in camera_obs:
        return

    live_dir = Path(model.live_frame_dir).expanduser()
    live_dir.mkdir(parents=True, exist_ok=True)

    image = Image.fromarray(camera_obs["rgb"].astype(np.uint8)).convert("RGB")
    latest_path = live_dir / getattr(model, "live_frame_name", "latest.jpg")
    tmp_path = live_dir / f".{latest_path.name}.tmp.jpg"
    image.save(tmp_path, format="JPEG", quality=90)
    tmp_path.replace(latest_path)


def eval(TASK_ENV, model, observation):

    if model.observation_window is None:
        instruction = TASK_ENV.get_instruction()
        model.set_language(instruction)

    _save_live_frame(model, observation)
    input_rgb_arr, input_state = encode_obs(observation)
    model.update_observation_window(input_rgb_arr, input_state)

    # ======== Get Action ========

    actions = model.get_action()[:model.pi0_step]

    for action in actions:
        TASK_ENV.take_action(action, action_type="qpos_direct")
        observation = TASK_ENV.get_obs()
        _save_live_frame(model, observation)
        input_rgb_arr, input_state = encode_obs(observation)
        model.update_observation_window(input_rgb_arr, input_state)

    # ============================


def reset_model(model):
    model.reset_obsrvationwindows()

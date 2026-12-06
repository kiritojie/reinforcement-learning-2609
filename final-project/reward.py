FAILURE_PENALTY = 2.0
SUCCESS_BONUS = 10.0

def baseline_reward(previous_frame, action, next_frame, info):
    reward = next_frame['score'] - previous_frame['score']

    if info["failed"]:
        reward -= FAILURE_PENALTY

    if info["success"]:
        reward += SUCCESS_BONUS

    return reward


# Improved reward function

#parameters
DISTANCE_SCALE = 400.0
REFERENCE_HEIGHT = 544.625
POSTURE_WEIGHT = 0.2
TIME_WEIGHT = 0.01

def normalized_height(frame):

    head_y = frame["bodies"][10]["y"]
    l_foot_y = frame["bodies"][3]["y"]
    r_foot_y = frame["bodies"][11]["y"]

    height = (l_foot_y + r_foot_y) / 2 - head_y
    return max(0.0, min(1.0, height / REFERENCE_HEIGHT))

def improved_reward(previous_frame, action, next_frame, info):

    progress = (
        next_frame["view_target_x"] - previous_frame["view_target_x"]
    ) / DISTANCE_SCALE

    posture = POSTURE_WEIGHT * (normalized_height(next_frame) 
        - normalized_height(previous_frame))

    time_penalty = TIME_WEIGHT * (
        next_frame["sim_time"] - previous_frame["sim_time"]
    )

    reward = progress + posture - time_penalty

    if info["failed"]:
        reward -= FAILURE_PENALTY

    if info["success"]:
        reward += SUCCESS_BONUS

    return float(reward)

def get_reward_function(mode):
    if mode == "baseline":
        return baseline_reward

    if mode == "improved":
        return improved_reward

    raise ValueError(f"Unknown reward mode: {mode}")
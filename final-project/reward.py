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



# Reward V2
GAIT_WEIGHT = 2.0
LEG_MOTION_REF = 1.0


def gait_reward_v2(previous_frame, action, next_frame, info):

    progress = (next_frame["view_target_x"]
                - previous_frame["view_target_x"]) / DISTANCE_SCALE

    dt = next_frame["sim_time"] - previous_frame["sim_time"]

    # Dynamic leg motion
    def foot_separation(frame):
        return (frame["bodies"][3]["x"]
                - frame["bodies"][11]["x"]) / DISTANCE_SCALE

    motion = abs(foot_separation(next_frame)
                 - foot_separation(previous_frame)) / dt if dt > 0 else 0.0

    gait = min(motion / LEG_MOTION_REF, 1.0)

    reward = progress + GAIT_WEIGHT * max(progress, 0) * gait - TIME_WEIGHT * dt

    if info["failed"]:
        reward -= FAILURE_PENALTY

    if info["success"]:
        reward += SUCCESS_BONUS

    return float(reward)

# Reward V3
PROGRESS_WEIGHT = 5.0
GAIT_PENALTY = 0.5


def gait_reward_v3(previous_frame, action, next_frame, info):

    progress = (next_frame["view_target_x"]
                - previous_frame["view_target_x"]) / DISTANCE_SCALE

    dt = next_frame["sim_time"] - previous_frame["sim_time"]

    def foot_separation(frame):
        return (frame["bodies"][3]["x"]
                - frame["bodies"][11]["x"]) / DISTANCE_SCALE

    motion = abs(foot_separation(next_frame)
                 - foot_separation(previous_frame)) / dt if dt > 0 else 0.0

    gait = min(motion / LEG_MOTION_REF, 1.0)

    reward = PROGRESS_WEIGHT * (
        progress - GAIT_PENALTY * max(progress, 0) * (1 - gait)
    ) - TIME_WEIGHT * dt

    if info["failed"]:
        reward -= FAILURE_PENALTY

    if info["success"]:
        reward += SUCCESS_BONUS

    return float(reward)

# No Posture Reward
def no_posture_reward(previous_frame, action, next_frame, info):

    progress = (next_frame["view_target_x"]
                - previous_frame["view_target_x"]) / DISTANCE_SCALE

    dt = next_frame["sim_time"] - previous_frame["sim_time"]

    reward = progress - 0.01 * dt

    if info["failed"]:
        reward -= 2.0

    if info["success"]:
        reward += 10.0

    return float(reward)


# V3-A-F10 Reward
def v3a_f10_reward(previous_frame, action, next_frame, info):

    progress = (next_frame["view_target_x"]
                - previous_frame["view_target_x"]) / DISTANCE_SCALE

    dt = next_frame["sim_time"] - previous_frame["sim_time"]

    reward = 5.0 * progress - 0.01 * dt

    if info["failed"]:
        reward -= 10.0

    if info["success"]:
        reward += 10.0

    return float(reward)

# Reward selector
def get_reward_function(mode):

    reward_functions = {
        "baseline": baseline_reward,
        "improved": improved_reward,
        "gait_v2": gait_reward_v2,
        "gait_v3": gait_reward_v3,
        "no_posture": no_posture_reward,
        "v3a_f10": v3a_f10_reward,
    }

    if mode not in reward_functions:
        raise ValueError(f"Unknown reward mode: {mode}")

    return reward_functions[mode]